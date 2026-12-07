#include "histogram_viewer.hpp"

#include "configuration.hpp"
#include "console.hpp"
#include "dataset.hpp"
#include "feature.hpp"
#include "feature_manager.hpp"
#include "segmentation.hpp"
#include "settings.hpp"

#include <qactiongroup.h>
#include <qevent.h>
#include <qfiledialog.h>
#include <qlabel.h>
#include <qlayout.h>
#include <qmenu.h>
#include <qmessagebox.h>
#include <qpainter.h>
#include <qpainterpath.h>
#include <qspinbox.h>
#include <qwidgetaction.h>

HistogramViewer::HistogramViewer( Database& database ) : _database { database }
{
    this->setMouseTracking( true );

    // Groups (segments, samples or both) of the visible samples; the bars of all pixels only
    // count visible samples too
    _segmentation_histogram.update_grouping( _database.grouping() );
    _histogram.update_sample_layout( _database.sample_layout() );
    QObject::connect( &_database, &Database::sample_layout_changed, this, [this] ( QSharedPointer<SampleLayout> sample_layout )
    {
        _histogram.update_sample_layout( sample_layout );
    } );

    // Last display choice
    const auto display = Settings::value( "histogram_display", nlohmann::json::object() );
    if( display.is_object() )
    {
        _outlines = display.value( "outlines", false );
        _percent = display.value( "percent", false );
    }

    QObject::connect( &_histogram, &Histogram::edges_changed, this, [this]
    {
        const auto& edges = _histogram.edges();
        const auto precision = utility::stepsize_to_precision( edges[1] - edges[0] ) + 1;

        auto ticks = std::vector<Tick> {};
        for( const auto edge : edges )
        {
            ticks.push_back( Tick { edge, QString::number( edge, 'f', precision ) } );
        }
        this->update_xaxis_ticks( std::move( ticks ) );

        const auto range = edges.last() - edges.first();
        this->update_xaxis_bounds( { edges.first() - 0.01 * range, edges.last() + 0.01 * range } );
        this->update_xaxis_domain( { edges.first() - 0.01 * range, edges.last() + 0.01 * range } );
        this->update();
    } );
    QObject::connect( &_histogram, &Histogram::counts_changed, this, &HistogramViewer::update_yaxis );
    QObject::connect( &_segmentation_histogram, &StackedHistogram::edges_changed, this, qOverload<>( &QWidget::update ) );
    QObject::connect( &_segmentation_histogram, &StackedHistogram::counts_changed, this, [this]
    {
        if( _outlines || _percent )
        {
            this->update_yaxis();
        }
        this->update();
    } );

    const auto segmentation = _database.segmentation();
    QObject::connect( segmentation.get(), &Segmentation::segment_color_changed, this, qOverload<>( &QWidget::update ) );
    QObject::connect( &_database, &Database::highlighted_element_index_changed, this, qOverload<>( &QWidget::update ) );
}

QSharedPointer<const Feature> HistogramViewer::feature() const
{
    return _histogram.feature();
}
void HistogramViewer::update_feature( QSharedPointer<const Feature> feature )
{
    _histogram.update_feature( feature );
    _segmentation_histogram.update_feature( feature );
}

uint32_t HistogramViewer::bincount() const noexcept
{
    return _histogram.bincount();
}
void HistogramViewer::update_bincount( uint32_t bincount )
{
    _histogram.update_bincount( bincount );
    _segmentation_histogram.update_bincount( bincount );
}

namespace
{
    uint64_t total_count( const Array<uint32_t>& counts )
    {
        auto total = uint64_t { 0 };
        for( const auto count : counts )
        {
            total += count;
        }
        return total;
    }
}

double HistogramViewer::bin_value( uint32_t count, uint64_t total ) const
{
    if( _percent )
    {
        return total > 0 ? 100.0 * count / static_cast<double>( total ) : 0.0;
    }
    return static_cast<double>( count );
}

void HistogramViewer::update_yaxis()
{
    const auto& counts = _histogram.counts();
    const auto global_total = total_count( counts );

    auto maximum = 0.0;
    for( uint32_t bin = 0; bin < counts.size(); ++bin )
    {
        maximum = std::max( maximum, this->bin_value( counts[bin], global_total ) );
    }
    // Stacked bars never exceed the bars of all pixels; outlines and percentages may
    if( _outlines || _percent )
    {
        for( const auto& group_counts : _segmentation_histogram.counts() )
        {
            const auto group_total = total_count( group_counts );
            for( uint32_t bin = 0; bin < group_counts.size(); ++bin )
            {
                maximum = std::max( maximum, this->bin_value( group_counts[bin], group_total ) );
            }
        }
    }

    maximum = std::max( 1.0, maximum );
    this->update_yaxis_bounds( { 0.0, maximum + 0.01 * maximum } );
    this->update_yaxis_domain( { 0.0, maximum + 0.01 * maximum } );
    this->update();
}

void HistogramViewer::update_display( bool outlines, bool percent )
{
    _outlines = outlines;
    _percent = percent;
    Settings::update_value( "histogram_display", nlohmann::json { { "outlines", _outlines }, { "percent", _percent } } );
    this->update_yaxis();
}

void HistogramViewer::paintEvent( QPaintEvent* event )
{
    auto painter = QPainter { this };
    painter.setRenderHint( QPainter::Antialiasing, true );
    painter.setClipRect( this->content_rectangle() );

    const auto content_rectangle = this->content_rectangle();
    const auto& edges = _histogram.edges();
    const auto& counts = _histogram.counts();
    const auto global_total = total_count( counts );

    const auto grouping = _database.grouping();
    const auto& groups = grouping->groups();
    const auto& group_counts = _segmentation_histogram.counts();
    const auto stacked = !_outlines && !_percent;

    auto edges_screen = Array<double>::allocate( edges.size() );
    for( uint32_t index = 0; index < edges.size(); ++index )
    {
        edges_screen[index] = this->world_to_screen_x( edges.value( index ) );
    }

    const auto xaxis_screen = this->world_to_screen_y( 0.0 );
    auto bins_value = std::vector<double>( this->bincount(), 0.0 );
    auto bins_bottom = std::vector<double>( this->bincount(), xaxis_screen );

    struct HoveredObject
    {
        QRectF rectangle {};
        QColor color {};
        uint32_t bin = 0;
        int32_t group = -1;
    } hovered_object;

    // Bars, stacked on what was drawn before
    const auto render_histogram = [&] ( const Array<uint32_t>& counts, uint64_t total, const QColor& color, int32_t group )
    {
        painter.setPen( QPen { QBrush { config::palette[600] }, 1.0 } );
        painter.setBrush( QBrush { color } );

        for( uint32_t bin = 0; bin < this->bincount() && bin < counts.size(); ++bin ) if( counts[bin] > 0 )
        {
            const auto value = this->bin_value( counts[bin], total );
            const auto left = edges_screen[bin];
            const auto right = edges_screen[bin + 1];
            const auto top = this->world_to_screen_y( bins_value[bin] + value );
            const auto bottom = bins_bottom[bin];

            const auto rectangle = QRectF { left, top, right - left, bottom - top };
            if( rectangle.contains( _cursor_position ) )
            {
                hovered_object = { rectangle, color, bin, group };
            }

            painter.drawRect( rectangle );

            bins_value[bin] += value;
            bins_bottom[bin] = top;
        }
    };

    // All pixels (of the visible samples)
    render_histogram( counts, global_total, config::palette[200], -1 );
    const auto hovered_object_global = hovered_object;
    hovered_object = {};

    std::fill( bins_value.begin(), bins_value.end(), 0.0 );
    std::fill( bins_bottom.begin(), bins_bottom.end(), xaxis_screen );

    if( stacked )
    {
        for( size_t group = 0; group < groups.size() && group < group_counts.size(); ++group )
        {
            render_histogram( group_counts[group], total_count( group_counts[group] ), groups[group].color, static_cast<int32_t>( group ) );
        }
    }
    else
    {
        // Outlines: one step line per group, so groups of different sizes can be compared
        painter.setBrush( Qt::NoBrush );
        for( size_t group = 0; group < groups.size() && group < group_counts.size(); ++group )
        {
            const auto& counts_group = group_counts[group];
            const auto total = total_count( counts_group );
            if( total == 0 )
            {
                continue;
            }

            auto path = QPainterPath { QPointF { edges_screen[0], xaxis_screen } };
            for( uint32_t bin = 0; bin < this->bincount() && bin < counts_group.size(); ++bin )
            {
                const auto top = this->world_to_screen_y( this->bin_value( counts_group[bin], total ) );
                path.lineTo( edges_screen[bin], top );
                path.lineTo( edges_screen[bin + 1], top );
            }
            path.lineTo( edges_screen[this->bincount()], xaxis_screen );

            painter.setPen( QPen { QBrush { groups[group].color }, 2.0, groups[group].style } );
            painter.drawPath( path );
        }
    }
    const auto hovered_object_group = hovered_object;

    // Highlight hovered rectangle
    painter.setBrush( Qt::NoBrush );
    if( hovered_object_group.rectangle.width() )
    {
        painter.setPen( QPen { QBrush { config::palette[600] }, 2.0 } );
        painter.drawRect( hovered_object_group.rectangle );
    }
    else if( hovered_object_global.rectangle.width() )
    {
        painter.setPen( QPen { QBrush { config::palette[600] }, 2.0 } );
        painter.drawRect( hovered_object_global.rectangle );
    }

    // Render hovered rectangle information
    auto labels_string = QString {};
    auto values_string = QString {};
    const auto append = [&] ( const QString& label, const QString& value )
    {
        if( !labels_string.isEmpty() )
        {
            labels_string += '\n';
            values_string += '\n';
        }
        labels_string += label;
        values_string += value;
    };

    if( stacked )
    {
        if( hovered_object_global.rectangle.width() )
        {
            const auto percentage = global_total > 0 ? counts[hovered_object_global.bin] / static_cast<double>( global_total ) : 0.0;
            append( "Bin:", QString::number( 100.0 * percentage, 'f', 1 ) + " % of pixels" );
        }
        if( hovered_object_group.rectangle.width() && hovered_object_group.group >= 0 )
        {
            const auto group = static_cast<size_t>( hovered_object_group.group );
            const auto group_count = group_counts[group][hovered_object_group.bin];
            const auto group_total = total_count( group_counts[group] );
            const auto percentage_group = group_total > 0 ? group_count / static_cast<double>( group_total ) : 0.0;
            const auto bin_count = counts[hovered_object_group.bin];
            const auto percentage_bin = bin_count > 0 ? group_count / static_cast<double>( bin_count ) : 0.0;

            append( "Group:", groups[group].label );
            append( "Bin:", QString::number( 100.0 * percentage_group, 'f', 1 ) + " % of group" );
            append( "Group:", QString::number( 100.0 * percentage_bin, 'f', 1 ) + " % of bin" );
        }
    }
    else if( QRectF { content_rectangle }.contains( _cursor_position ) )
    {
        // Outlines: every group's value in the bin under the cursor
        for( uint32_t bin = 0; bin < this->bincount(); ++bin )
        {
            if( _cursor_position.x() >= edges_screen[bin] && _cursor_position.x() < edges_screen[bin + 1] )
            {
                const auto precision = utility::stepsize_to_precision( edges[1] - edges[0] ) + 1;
                append( "Bin:", QString::number( edges[bin], 'f', precision ) + " to " + QString::number( edges[bin + 1], 'f', precision ) );
                const auto shown = std::min<size_t>( groups.size(), 12 );
                for( size_t group = 0; group < shown && group < group_counts.size(); ++group )
                {
                    const auto value = this->bin_value( group_counts[group][bin], total_count( group_counts[group] ) );
                    append( groups[group].label + ':', _percent ? QString::number( value, 'f', 1 ) + " %" : QString::number( value, 'f', 0 ) );
                }
                if( groups.size() > shown )
                {
                    append( "", QString { "+ %1 more" }.arg( groups.size() - shown ) );
                }

                painter.setPen( QPen { QBrush { config::palette[600] }, 1.0, Qt::DotLine } );
                painter.drawRect( QRectF { QPointF { edges_screen[bin], static_cast<double>( content_rectangle.top() ) }, QPointF { edges_screen[bin + 1], xaxis_screen } } );
                break;
            }
        }
    }

    if( labels_string.size() || values_string.size() )
    {
        auto labels_rectangle = painter.fontMetrics().boundingRect( QRect { 0, 0, 10000, 10000 }, Qt::TextWordWrap, labels_string ).toRectF();
        auto values_rectangle = painter.fontMetrics().boundingRect( QRect { 0, 0, 10000, 10000 }, Qt::TextWordWrap, values_string ).toRectF();

        values_rectangle.moveTopRight( content_rectangle.topRight() + QPointF { -10.0, 10.0 } );
        labels_rectangle.moveRight( values_rectangle.left() - 10.0 );
        labels_rectangle.moveTop( values_rectangle.top() );

        auto background_rectangle = labels_rectangle.united( values_rectangle ).marginsAdded( QMarginsF { 5.0, 5.0, 5.0, 5.0 } );

        painter.setPen( Qt::NoPen );
        painter.setBrush( QBrush { QColor { 255, 255, 255, 200 } } );
        painter.drawRoundedRect( background_rectangle, 5.0, 5.0 );

        painter.setPen( Qt::black );
        painter.drawText( labels_rectangle, Qt::AlignLeft | Qt::AlignTop, labels_string );
        painter.drawText( values_rectangle, Qt::AlignRight | Qt::AlignTop, values_string );
    }

    // Legend when the groups are not simply the segments
    if( grouping->effective_mode() != ElementGrouping::Mode::eSegment )
    {
        grouping->draw_legend( painter, content_rectangle, !stacked );
    }

    // Render highlighted element
    if( const auto element_index = _database.highlighted_element_index(); element_index.has_value() )
    {
        if( const auto feature = _histogram.feature() )
        {
            const auto& feature_values = feature->values();
            const auto xscreen = this->world_to_screen_x( feature_values[*element_index] );
            painter.setPen( QPen { QColor { config::palette[500] }, 1.0, Qt::DashLine } );
            painter.drawLine(
                QPointF { xscreen, static_cast<double>( content_rectangle.bottom() ) },
                QPointF { xscreen, static_cast<double>( content_rectangle.top() ) }
            );
        }
    }

    painter.setClipRect( this->rect() );

    // Render current feature
    if( const auto feature = _histogram.feature() )
    {
        const auto& string = feature->identifier();

        painter.save();
        auto font = painter.font();
        font.setBold( true );
        painter.setFont( font );

        auto rectangle = painter.fontMetrics().boundingRect( string ).toRectF().marginsAdded( QMarginsF { 5.0, 2.0, 5.0, 2.0 } );
        rectangle.moveCenter( content_rectangle.center() );
        rectangle.moveTop( content_rectangle.top() );

        painter.setPen( Qt::NoPen );
        painter.setBrush( QBrush { QColor { 255, 255, 255, 200 } } );
        painter.drawRoundedRect( rectangle, 2.0, 2.0 );

        painter.setPen( Qt::black );
        painter.drawText( rectangle, Qt::AlignCenter, string );

        painter.restore();
    }

    PlottingWidget::paintEvent( event );
}

void HistogramViewer::mousePressEvent( QMouseEvent* event )
{
    if( event->button() == Qt::RightButton )
    {
        auto context_menu = QMenu { this };

        auto spinbox_bincount = new QSpinBox {};
        spinbox_bincount->setRange( 1, 1000 );
        spinbox_bincount->setValue( this->bincount() );
        spinbox_bincount->setSuffix( " bins" );
        QObject::connect( spinbox_bincount, qOverload<int>( &QSpinBox::valueChanged ), this, &HistogramViewer::update_bincount );

        auto widget_action = new QWidgetAction { &context_menu };
        widget_action->setDefaultWidget( spinbox_bincount );
        context_menu.addAction( widget_action );

        const auto features = _database.features();
        auto feature_menu = context_menu.addMenu( "Change Feature" );
        auto feature_action_group = new QActionGroup { feature_menu };
        feature_action_group->setExclusive( true );

        for( qsizetype feature_index = 0; feature_index < features->object_count(); ++feature_index )
        {
            const auto feature = features->object( feature_index );
            auto action = feature_menu->addAction( feature->identifier(), [this, feature]
            {
                this->update_feature( feature );
            } );
            action->setCheckable( true );
            action->setChecked( feature == _histogram.feature() );
        }

        context_menu.addAction( "Feature Manager", [this] { FeatureManager::execute( _database ); } );

        _database.grouping()->populate_menu( context_menu );
        auto outlines_action = context_menu.addAction( "Outlines Instead of Stacked Bars", [this] { this->update_display( !_outlines, _percent ); } );
        outlines_action->setCheckable( true );
        outlines_action->setChecked( _outlines || _percent );
        outlines_action->setEnabled( !_percent );
        auto percent_action = context_menu.addAction( "Percent of Each Group", [this] { this->update_display( _outlines, !_percent ); } );
        percent_action->setCheckable( true );
        percent_action->setChecked( _percent );
        percent_action->setToolTip( "Each group's bins add up to 100 %; shown as outlines" );

        context_menu.addAction( "Export", [this] { this->export_histograms(); } );
        this->populate_context_menu( context_menu );

        context_menu.exec( event->globalPosition().toPoint() );
    }

    this->update();
}
void HistogramViewer::mouseMoveEvent( QMouseEvent* event )
{
    _cursor_position = event->position();
    this->update();
}
void HistogramViewer::leaveEvent( QEvent* event )
{
    _cursor_position = QPointF { -1.0, -1.0 };
    this->update();
}

void HistogramViewer::export_histograms() const
{
    const auto filepath = QFileDialog::getSaveFileName( nullptr, "Export Histograms...", "", "*.csv", nullptr );
    if( !filepath.isEmpty() )
    {
        auto file = QFile { filepath };
        if( !file.open( QFile::WriteOnly | QFile::Text ) )
        {
            QMessageBox::critical( nullptr, "", "Failed to open file" );
            return;
        }

        // The numbers the plot shows: counts, or percent of each row's total. total_count: pixels
        // with a value in any bin (visible samples only).
        auto stream = QTextStream { &file };
        stream << "identifier,color,total_count,values";

        const auto& edges = _histogram.edges();
        const auto precision = utility::stepsize_to_precision( edges[1] - edges[0] ) + 1;
        for( uint32_t bin = 0; bin < this->bincount(); ++bin )
        {
            stream << "," << QString::number( edges[bin], 'f', precision ) << " to " << QString::number( edges[bin + 1], 'f', precision );
        }
        stream << '\n';

        const auto write_histogram = [this, &stream] ( const QString& identifier, const QColor& color, const Array<uint32_t>& counts )
        {
            const auto total = total_count( counts );
            stream << identifier << "," << color.name() << "," << total << "," << ( _percent ? "percent" : "count" );
            for( const auto count : counts )
            {
                stream << ',' << this->bin_value( count, total );
            }
            stream << '\n';
        };

        write_histogram( "Dataset", QColor { 0, 0, 0 }, _histogram.counts() );

        const auto& groups = _database.grouping()->groups();
        const auto& group_counts = _segmentation_histogram.counts();
        for( size_t group = 0; group < groups.size() && group < group_counts.size(); ++group )
        {
            write_histogram( groups[group].label, groups[group].color, group_counts[group] );
        }
    }
}
