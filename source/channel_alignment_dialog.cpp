#include "channel_alignment_dialog.hpp"

#include "settings.hpp"

#include <qboxlayout.h>
#include <qcheckbox.h>
#include <qcolor.h>
#include <qdialogbuttonbox.h>
#include <qformlayout.h>
#include <qgroupbox.h>
#include <qheaderview.h>
#include <qinputdialog.h>
#include <qlabel.h>
#include <qlistwidget.h>
#include <qmessagebox.h>
#include <qpushbutton.h>
#include <qspinbox.h>
#include <qsplitter.h>
#include <qtablewidget.h>

namespace
{
    QString position_text( const std::optional<double>& position )
    {
        return position ? QString::number( *position, 'g', 8 ) : QString { "-" };
    }
}

ChannelAlignmentDialog::ChannelAlignmentDialog( std::vector<channel_alignment::ProjectChannel> project, channel_alignment::Alignment alignment, const QString& title )
    : QDialog {}, _project { std::move( project ) }, _alignment { std::move( alignment ) }
{
    this->setWindowTitle( title );
    this->resize( 1100, 750 );

    _summary = new QLabel {};
    _summary->setWordWrap( true );

    _table = new QTableWidget {};
    _table->setColumnCount( 4 );
    _table->setHorizontalHeaderLabels( { "Project channel", "Position", "Channel in this file (double-click to change)", "Matched by" } );
    _table->horizontalHeader()->setSectionResizeMode( QHeaderView::Interactive );
    _table->horizontalHeader()->setStretchLastSection( true );
    _table->setEditTriggers( QAbstractItemView::NoEditTriggers );
    _table->setSelectionBehavior( QAbstractItemView::SelectRows );
    _table->setSelectionMode( QAbstractItemView::SingleSelection );
    _table->setColumnWidth( 0, 220 );
    _table->setColumnWidth( 2, 320 );
    QObject::connect( _table, &QTableWidget::cellDoubleClicked, this, [this] ( int row, int ) { this->edit_row( row ); } );

    _unassigned = new QListWidget {};
    _unassigned->setSelectionMode( QAbstractItemView::ExtendedSelection );

    auto button_add_new = new QPushButton { "Add as new channels" };
    button_add_new->setToolTip( "Each selected channel becomes a project channel of its own, missing in the other samples" );
    QObject::connect( button_add_new, &QPushButton::clicked, this, [this]
    {
        auto sources = std::vector<uint32_t> {};
        for( const auto item : _unassigned->selectedItems() )
        {
            sources.push_back( item->data( Qt::UserRole ).toUInt() );
        }
        for( const auto source : sources )
        {
            _alignment.add_as_new( source );
        }
        _alignment.sort_by_position();
        this->refresh();
    } );

    auto button_assign = new QPushButton { "Assign to selected row" };
    button_assign->setToolTip( "The selected channel fills the project channel selected in the table" );
    QObject::connect( button_assign, &QPushButton::clicked, this, [this]
    {
        const auto items = _unassigned->selectedItems();
        const auto row = _table->currentRow();
        if( items.size() != 1 || row < 0 )
        {
            QMessageBox::information( this, "Assign Channel", "Select one channel in the list and one row in the table." );
            return;
        }
        _alignment.assign( static_cast<uint32_t>( row ), items.front()->data( Qt::UserRole ).toUInt() );
        this->refresh();
    } );

    auto unassigned_box = new QGroupBox { "Channels of this file not used" };
    auto unassigned_layout = new QVBoxLayout { unassigned_box };
    unassigned_layout->addWidget( _unassigned, 1 );
    unassigned_layout->addWidget( button_add_new );
    unassigned_layout->addWidget( button_assign );

    _issues = new QListWidget {};
    _issues->setWordWrap( true );
    auto issues_box = new QGroupBox { "Conflicts and warnings" };
    auto issues_layout = new QVBoxLayout { issues_box };
    issues_layout->addWidget( _issues );

    // Matching options
    _absolute_tolerance = new QDoubleSpinBox {};
    _absolute_tolerance->setDecimals( 6 );
    _absolute_tolerance->setRange( 0.0, 1000.0 );
    _absolute_tolerance->setSingleStep( 0.001 );
    _absolute_tolerance->setSpecialValueText( "off" );
    _absolute_tolerance->setValue( _alignment.options.absolute_tolerance.value_or( 0.0 ) );

    _relative_tolerance = new QDoubleSpinBox {};
    _relative_tolerance->setDecimals( 2 );
    _relative_tolerance->setRange( 0.0, 1e6 );
    _relative_tolerance->setSuffix( " ppm" );
    _relative_tolerance->setSpecialValueText( "off" );
    _relative_tolerance->setValue( _alignment.options.relative_tolerance_ppm.value_or( 0.0 ) );

    _match_named_by_position = new QCheckBox { "Also match differently named channels by position" };
    _match_named_by_position->setToolTip( "Off by default: overlapping lines such as As Ka and Pb La would be merged" );
    _match_named_by_position->setChecked( _alignment.options.match_named_by_position );

    auto button_rematch = new QPushButton { "Match again" };
    button_rematch->setToolTip( "Discards manual changes and matches the file with these tolerances" );
    QObject::connect( button_rematch, &QPushButton::clicked, this, &ChannelAlignmentDialog::rematch );

    auto options_box = new QGroupBox { "Matching by position" };
    auto options_layout = new QFormLayout { options_box };
    options_layout->addRow( "Absolute tolerance", _absolute_tolerance );
    options_layout->addRow( "Relative tolerance", _relative_tolerance );
    options_layout->addRow( _match_named_by_position );
    options_layout->addRow( button_rematch );

    auto side = new QWidget {};
    auto side_layout = new QVBoxLayout { side };
    side_layout->setContentsMargins( 0, 0, 0, 0 );
    side_layout->addWidget( unassigned_box, 2 );
    side_layout->addWidget( issues_box, 2 );
    side_layout->addWidget( options_box, 0 );

    auto splitter = new QSplitter { Qt::Horizontal };
    splitter->addWidget( _table );
    splitter->addWidget( side );
    splitter->setSizes( { 700, 400 } );

    auto buttons = new QDialogButtonBox { QDialogButtonBox::Ok | QDialogButtonBox::Cancel };
    QObject::connect( buttons, &QDialogButtonBox::accepted, this, [this]
    {
        const auto unused = _alignment.unassigned().size();
        if( unused > 0 )
        {
            const auto answer = QMessageBox::question( this, "Channel Alignment",
                QString { "%1 channel(s) of this file are not used and will not be imported. Continue?" }.arg( unused ) );
            if( answer != QMessageBox::Yes )
            {
                return;
            }
        }
        Settings::update_value( "channel_alignment_options", _alignment.options.to_json() );
        this->accept();
    } );
    QObject::connect( buttons, &QDialogButtonBox::rejected, this, &QDialog::reject );

    auto layout = new QVBoxLayout { this };
    layout->addWidget( _summary );
    layout->addWidget( splitter, 1 );
    layout->addWidget( buttons );

    this->refresh();
}

const channel_alignment::Alignment& ChannelAlignmentDialog::alignment() const noexcept
{
    return _alignment;
}

bool ChannelAlignmentDialog::needs_review( const std::vector<channel_alignment::ProjectChannel>& project, const channel_alignment::Alignment& alignment )
{
    if( project.empty() )
    {
        return false;
    }
    return !alignment.issues.empty() || alignment.new_channel_count() > 0 || !alignment.missing().isEmpty() || !alignment.unassigned().empty();
}

std::optional<channel_alignment::Alignment> ChannelAlignmentDialog::review(
    const std::vector<channel_alignment::ProjectChannel>& project,
    channel_alignment::Alignment alignment,
    const QString& title,
    bool always )
{
    if( !always && !ChannelAlignmentDialog::needs_review( project, alignment ) )
    {
        return alignment;
    }
    auto dialog = ChannelAlignmentDialog { project, std::move( alignment ), title };
    if( dialog.exec() != QDialog::Accepted )
    {
        return std::nullopt;
    }
    return dialog.alignment();
}

void ChannelAlignmentDialog::rematch()
{
    auto options = channel_alignment::Options {};
    options.absolute_tolerance = _absolute_tolerance->value() > 0.0 ? std::optional<double> { _absolute_tolerance->value() } : std::nullopt;
    options.relative_tolerance_ppm = _relative_tolerance->value() > 0.0 ? std::optional<double> { _relative_tolerance->value() } : std::nullopt;
    options.match_named_by_position = _match_named_by_position->isChecked();

    _alignment = channel_alignment::align( _project, _alignment.source_channels, options );
    this->refresh();
}

QString ChannelAlignmentDialog::source_label( uint32_t source_index ) const
{
    const auto& source = _alignment.source_channels[source_index];
    const auto position = source.effective_position();
    return position ? QString { "%1  (%2)" }.arg( source.name, position_text( position ) ) : source.name;
}

void ChannelAlignmentDialog::edit_row( int row )
{
    if( row < 0 || static_cast<size_t>( row ) >= _alignment.project_channels.size() )
    {
        return;
    }

    auto labels = QStringList { "(missing in this file)" };
    for( uint32_t source = 0; source < _alignment.source_channels.size(); ++source )
    {
        labels.append( this->source_label( source ) );
    }
    const auto current = _alignment.source_indices[static_cast<size_t>( row )] + 1;

    auto accepted = false;
    const auto choice = QInputDialog::getItem( this, "Channel in this file",
        QString { "Channel of this file for '%1':" }.arg( _alignment.project_channels[static_cast<size_t>( row )].name ),
        labels, current, false, &accepted );
    if( !accepted )
    {
        return;
    }
    const auto index = labels.indexOf( choice );
    _alignment.assign( static_cast<uint32_t>( row ), index > 0 ? std::optional<uint32_t> { static_cast<uint32_t>( index - 1 ) } : std::nullopt );
    this->refresh();
}

void ChannelAlignmentDialog::refresh()
{
    const auto& channels = _alignment.project_channels;

    _table->setRowCount( static_cast<int>( channels.size() ) );
    for( int row = 0; row < static_cast<int>( channels.size() ); ++row )
    {
        const auto index = static_cast<size_t>( row );
        const auto is_new = _alignment.previous_indices[index] < 0 && !_project.empty();
        const auto source = _alignment.source_indices[index];

        auto name_item = new QTableWidgetItem { channels[index].name + ( is_new ? "  (new)" : "" ) };
        auto position_item = new QTableWidgetItem { position_text( channels[index].position ) };
        auto source_item = new QTableWidgetItem { source >= 0 ? this->source_label( static_cast<uint32_t>( source ) ) : QString { "(missing)" } };
        auto rule_item = new QTableWidgetItem { channel_alignment::rule_name( _alignment.rules[index] ) };

        if( source < 0 )
        {
            source_item->setForeground( QColor { 160, 160, 160 } );
        }
        if( is_new )
        {
            name_item->setForeground( QColor { 0, 110, 200 } );
        }

        _table->setItem( row, 0, name_item );
        _table->setItem( row, 1, position_item );
        _table->setItem( row, 2, source_item );
        _table->setItem( row, 3, rule_item );
    }

    _unassigned->clear();
    for( const auto source : _alignment.unassigned() )
    {
        auto item = new QListWidgetItem { this->source_label( source ) };
        item->setData( Qt::UserRole, source );
        _unassigned->addItem( item );
    }

    _issues->clear();
    for( const auto& issue : _alignment.issues )
    {
        auto item = new QListWidgetItem { ( issue.conflict ? "Conflict: " : "Warning: " ) + issue.message };
        item->setForeground( issue.conflict ? QColor { 200, 40, 40 } : QColor { 150, 110, 0 } );
        _issues->addItem( item );
    }

    const auto matched = static_cast<int>( std::count_if( _alignment.source_indices.begin(), _alignment.source_indices.end(), [] ( int32_t index ) { return index >= 0; } ) );
    _summary->setText( QString { "%1 of the file's %2 channels are matched to project channels; %3 new, %4 project channel(s) missing in this file, %5 not used, %6 conflict(s)." }
        .arg( matched )
        .arg( _alignment.source_channels.size() )
        .arg( _project.empty() ? 0 : _alignment.new_channel_count() )
        .arg( _alignment.missing().size() )
        .arg( _alignment.unassigned().size() )
        .arg( _alignment.conflicts().size() ) );
}
