#include "element_grouping.hpp"

#include "sample_layout.hpp"
#include "segmentation.hpp"
#include "settings.hpp"

#include <qactiongroup.h>
#include <qmenu.h>
#include <qpainter.h>

namespace
{
    // Line styles telling samples (or segments) apart when the colour shows the other
    constexpr Qt::PenStyle line_styles[] = { Qt::SolidLine, Qt::DashLine, Qt::DotLine, Qt::DashDotLine, Qt::DashDotDotLine };
    Qt::PenStyle line_style( uint32_t index )
    {
        return line_styles[index % std::size( line_styles )];
    }
}

ElementGrouping::ElementGrouping( QSharedPointer<const Segmentation> segmentation, QSharedPointer<const SampleLayout> sample_layout )
    : QObject {}
    , _segmentation { std::move( segmentation ) }
{
    // The last choice
    const auto settings = Settings::value( "plot_grouping", nlohmann::json::object() );
    if( settings.is_object() )
    {
        if( const auto mode = ElementGrouping::mode_from_name( QString::fromStdString( settings.value( "mode", std::string {} ) ) ) )
        {
            _mode = *mode;
        }
        _colouring = settings.value( "colouring", std::string {} ) == "sample" ? Colouring::eSample : Colouring::eSegment;
    }

    if( _segmentation )
    {
        const auto segmentation_pointer = _segmentation.get();
        QObject::connect( segmentation_pointer, &Segmentation::segment_numbers_changed, this, &ElementGrouping::invalidate );
        QObject::connect( segmentation_pointer, &Segmentation::segment_count_changed, this, &ElementGrouping::invalidate );
        QObject::connect( segmentation_pointer, &Segmentation::segment_color_changed, this, &ElementGrouping::invalidate );
        QObject::connect( segmentation_pointer, &Segmentation::segment_identifier_changed, this, &ElementGrouping::invalidate );
    }
    this->update_sample_layout( std::move( sample_layout ) );
}

ElementGrouping::Mode ElementGrouping::mode() const noexcept
{
    return _mode;
}
void ElementGrouping::update_mode( Mode mode )
{
    if( _mode != mode )
    {
        _mode = mode;
        this->save_settings();
        this->invalidate();
    }
}
ElementGrouping::Mode ElementGrouping::effective_mode() const
{
    return this->has_samples() ? _mode : Mode::eSegment;
}
ElementGrouping::Colouring ElementGrouping::colouring() const noexcept
{
    return _colouring;
}
void ElementGrouping::update_colouring( Colouring colouring )
{
    if( _colouring != colouring )
    {
        _colouring = colouring;
        this->save_settings();
        this->invalidate();
    }
}

void ElementGrouping::update_sample_layout( QSharedPointer<const SampleLayout> sample_layout )
{
    if( _sample_layout == sample_layout )
    {
        return;
    }
    if( _sample_layout )
    {
        QObject::disconnect( _sample_layout.get(), nullptr, this, nullptr );
    }
    _sample_layout = std::move( sample_layout );
    if( _sample_layout )
    {
        QObject::connect( _sample_layout.get(), &SampleLayout::visibility_changed, this, &ElementGrouping::invalidate );
        QObject::connect( _sample_layout.get(), &SampleLayout::samples_changed, this, &ElementGrouping::invalidate );
        QObject::connect( _sample_layout.get(), &SampleLayout::layout_changed, this, &ElementGrouping::invalidate );
    }
    this->invalidate();
}
bool ElementGrouping::has_samples() const
{
    return _sample_layout && _sample_layout->sample_count() > 1;
}

const std::vector<ElementGrouping::Group>& ElementGrouping::groups() const
{
    if( !_valid )
    {
        this->compute();
    }
    return _groups;
}
const Array<int32_t>& ElementGrouping::element_groups() const
{
    if( !_valid )
    {
        this->compute();
    }
    return _element_groups;
}
std::vector<std::vector<uint32_t>> ElementGrouping::group_elements() const
{
    const auto& groups = this->groups();
    const auto& element_groups = this->element_groups();

    auto group_elements = std::vector<std::vector<uint32_t>>( groups.size() );
    for( size_t group = 0; group < groups.size(); ++group )
    {
        group_elements[group].reserve( static_cast<size_t>( groups[group].element_count ) );
    }
    for( uint32_t element_index = 0; element_index < element_groups.size(); ++element_index )
    {
        if( const auto group = element_groups[element_index]; group >= 0 )
        {
            group_elements[static_cast<size_t>( group )].push_back( element_index );
        }
    }
    return group_elements;
}

void ElementGrouping::populate_menu( QMenu& menu )
{
    auto group_menu = menu.addMenu( "Group By" );
    group_menu->setEnabled( this->has_samples() );
    group_menu->setToolTip( "Needs a project with more than one sample" );

    auto modes = new QActionGroup { group_menu };
    modes->setExclusive( true );
    for( const auto mode : { Mode::eSegment, Mode::eSample, Mode::eSampleSegment } )
    {
        auto action = group_menu->addAction( ElementGrouping::mode_name( mode ), [this, mode] { this->update_mode( mode ); } );
        action->setCheckable( true );
        action->setChecked( _mode == mode );
        modes->addAction( action );
    }

    group_menu->addSeparator();
    auto colourings = new QActionGroup { group_menu };
    colourings->setExclusive( true );
    const auto add_colouring = [&] ( const QString& text, Colouring colouring )
    {
        auto action = group_menu->addAction( text, [this, colouring] { this->update_colouring( colouring ); } );
        action->setCheckable( true );
        action->setChecked( _colouring == colouring );
        action->setEnabled( _mode == Mode::eSampleSegment );
        colourings->addAction( action );
    };
    add_colouring( "Colour by Segment, Line Style by Sample", Colouring::eSegment );
    add_colouring( "Colour by Sample, Line Style by Segment", Colouring::eSample );
}

void ElementGrouping::draw_legend( QPainter& painter, const QRectF& area, bool lines ) const
{
    const auto& groups = this->groups();
    if( groups.empty() )
    {
        return;
    }

    painter.save();
    const auto metrics = painter.fontMetrics();
    const auto row_height = metrics.height() + 2.0;
    const auto sample_width = 22.0;

    const auto available_rows = std::max<size_t>( 1, static_cast<size_t>( std::max( 0.0, area.height() - 30.0 ) / row_height ) );
    const auto shown = groups.size() <= available_rows ? groups.size() : available_rows - 1;
    const auto more = groups.size() - shown;
    const auto more_text = QString { "+ %1 more" }.arg( more );

    auto text_width = more > 0 ? metrics.horizontalAdvance( more_text ) : 0;
    for( size_t index = 0; index < shown; ++index )
    {
        text_width = std::max( text_width, metrics.horizontalAdvance( groups[index].label ) );
    }

    const auto rows = shown + ( more > 0 ? 1 : 0 );
    const auto rectangle = QRectF { area.left() + 10.0, area.top() + 10.0, sample_width + 14.0 + text_width, rows * row_height + 8.0 };

    painter.setPen( Qt::NoPen );
    painter.setBrush( QBrush { QColor { 255, 255, 255, 210 } } );
    painter.drawRoundedRect( rectangle, 4.0, 4.0 );

    for( size_t index = 0; index < shown; ++index )
    {
        const auto& group = groups[index];
        const auto top = rectangle.top() + 4.0 + index * row_height;
        const auto middle = top + row_height / 2.0;
        const auto left = rectangle.left() + 5.0;

        if( lines )
        {
            painter.setPen( QPen { QBrush { group.color }, 2.0, group.style } );
            painter.drawLine( QPointF { left, middle }, QPointF { left + sample_width, middle } );
        }
        else
        {
            auto fill = group.color;
            fill.setAlpha( 110 );
            painter.setPen( QPen { QBrush { group.color }, 1.5, group.style } );
            painter.setBrush( QBrush { fill } );
            painter.drawRect( QRectF { left, top + 3.0, sample_width, row_height - 6.0 } );
        }

        painter.setPen( Qt::black );
        painter.drawText( QRectF { left + sample_width + 6.0, top, text_width + 2.0, row_height }, Qt::AlignLeft | Qt::AlignVCenter, group.label );
    }
    if( more > 0 )
    {
        const auto top = rectangle.top() + 4.0 + shown * row_height;
        painter.setPen( QColor { 110, 110, 110 } );
        painter.drawText( QRectF { rectangle.left() + 5.0, top, sample_width + 8.0 + text_width, row_height }, Qt::AlignLeft | Qt::AlignVCenter, more_text );
    }
    painter.restore();
}

QString ElementGrouping::mode_name( Mode mode )
{
    switch( mode )
    {
    case Mode::eSegment: return "Segment";
    case Mode::eSample: return "Sample";
    case Mode::eSampleSegment: return "Sample x Segment";
    }
    return {};
}
std::optional<ElementGrouping::Mode> ElementGrouping::mode_from_name( const QString& name )
{
    for( const auto mode : { Mode::eSegment, Mode::eSample, Mode::eSampleSegment } )
    {
        if( ElementGrouping::mode_name( mode ) == name )
        {
            return mode;
        }
    }
    return std::nullopt;
}

void ElementGrouping::invalidate()
{
    _valid = false;
    emit groups_changed();
}

void ElementGrouping::save_settings() const
{
    Settings::update_value( "plot_grouping", nlohmann::json {
        { "mode", ElementGrouping::mode_name( _mode ).toStdString() },
        { "colouring", _colouring == Colouring::eSample ? "sample" : "segment" }
    } );
}

void ElementGrouping::compute() const
{
    _valid = true;
    _groups.clear();
    _element_groups = Array<int32_t> {};
    if( !_segmentation )
    {
        return;
    }

    const auto element_count = _segmentation->element_count();
    const auto segment_count = _segmentation->segment_count();
    const auto& segment_numbers = _segmentation->segment_numbers();

    // Samples: from the layout if it fits, otherwise everything is one sample
    const auto use_layout = _sample_layout && _sample_layout->sample_count() > 0 && _sample_layout->element_count() == element_count;
    const auto sample_count = use_layout ? _sample_layout->sample_count() : 1u;
    const auto* element_samples = use_layout ? &_sample_layout->element_samples() : nullptr;
    const auto sample_visible = [&] ( uint32_t sample ) { return !use_layout || _sample_layout->sample( sample ).visible; };
    const auto sample_name = [&] ( uint32_t sample ) { return use_layout ? _sample_layout->sample( sample ).name : QString { "All" }; };
    const auto sample_color = [&] ( uint32_t sample ) { return use_layout ? _sample_layout->sample( sample ).color.qcolor() : QColor { 90, 90, 90 }; };

    // Elements per segment and visible sample. Element index of a pair: segment * sample_count + sample
    auto pair_counts = std::vector<uint64_t>( static_cast<size_t>( segment_count ) * sample_count, 0 );
    for( uint32_t element_index = 0; element_index < element_count; ++element_index )
    {
        auto sample = uint32_t { 0 };
        if( element_samples )
        {
            const auto value = ( *element_samples )[element_index];
            if( value == 0 )
            {
                continue;
            }
            sample = static_cast<uint32_t>( value ) - 1;
        }
        const auto segment_number = segment_numbers[element_index];
        if( segment_number < segment_count )
        {
            ++pair_counts[static_cast<size_t>( segment_number ) * sample_count + sample];
        }
    }

    // Groups, and the group of every (segment, sample) pair
    auto pair_groups = std::vector<int32_t>( pair_counts.size(), -1 );
    const auto add_group = [&] ( Group group, const std::vector<size_t>& pairs )
    {
        for( const auto pair : pairs )
        {
            group.element_count += pair_counts[pair];
        }
        if( group.element_count == 0 )
        {
            return;
        }
        for( const auto pair : pairs )
        {
            pair_groups[pair] = static_cast<int32_t>( _groups.size() );
        }
        _groups.push_back( std::move( group ) );
    };

    const auto mode = this->effective_mode();
    auto pairs = std::vector<size_t> {};
    if( mode == Mode::eSegment )
    {
        for( uint32_t segment_number = 1; segment_number < segment_count; ++segment_number )
        {
            pairs.clear();
            for( uint32_t sample = 0; sample < sample_count; ++sample )
            {
                if( sample_visible( sample ) )
                {
                    pairs.push_back( static_cast<size_t>( segment_number ) * sample_count + sample );
                }
            }
            const auto& segment = _segmentation->segment( segment_number );
            add_group( Group { segment->identifier(), segment->color().qcolor(), Qt::SolidLine, static_cast<int32_t>( segment_number ), -1 }, pairs );
        }
    }
    else if( mode == Mode::eSample )
    {
        for( uint32_t sample = 0; sample < sample_count; ++sample )
        {
            if( !sample_visible( sample ) )
            {
                continue;
            }
            pairs.clear();
            for( uint32_t segment_number = 0; segment_number < segment_count; ++segment_number )
            {
                pairs.push_back( static_cast<size_t>( segment_number ) * sample_count + sample );
            }
            add_group( Group { sample_name( sample ), sample_color( sample ), Qt::SolidLine, -1, static_cast<int32_t>( sample ) }, pairs );
        }
    }
    else
    {
        // Segments side by side, each with its samples
        for( uint32_t segment_number = 1; segment_number < segment_count; ++segment_number )
        {
            const auto& segment = _segmentation->segment( segment_number );
            for( uint32_t sample = 0; sample < sample_count; ++sample )
            {
                if( !sample_visible( sample ) )
                {
                    continue;
                }
                auto group = Group {};
                group.label = segment->identifier() + " | " + sample_name( sample );
                group.segment_number = static_cast<int32_t>( segment_number );
                group.sample_index = static_cast<int32_t>( sample );
                if( _colouring == Colouring::eSegment )
                {
                    group.color = segment->color().qcolor();
                    group.style = line_style( sample );
                }
                else
                {
                    group.color = sample_color( sample );
                    group.style = line_style( segment_number - 1 );
                }
                add_group( std::move( group ), { static_cast<size_t>( segment_number ) * sample_count + sample } );
            }
        }
    }

    // Group of every element
    _element_groups = Array<int32_t> { element_count, -1 };
    for( uint32_t element_index = 0; element_index < element_count; ++element_index )
    {
        auto sample = uint32_t { 0 };
        if( element_samples )
        {
            const auto value = ( *element_samples )[element_index];
            if( value == 0 )
            {
                continue;
            }
            sample = static_cast<uint32_t>( value ) - 1;
        }
        const auto segment_number = segment_numbers[element_index];
        if( segment_number < segment_count )
        {
            _element_groups[element_index] = pair_groups[static_cast<size_t>( segment_number ) * sample_count + sample];
        }
    }
}
