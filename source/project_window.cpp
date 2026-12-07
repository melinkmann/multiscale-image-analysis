#include "project_window.hpp"

#include "channel_alignment_dialog.hpp"
#include "database.hpp"
#include "dataset.hpp"
#include "dataset_alignment_dialog.hpp"
#include "dataset_importer.hpp"
#include "embedding_creator.hpp"
#include "missing_values_dialog.hpp"
#include "project.hpp"
#include "settings.hpp"
#include "workspace.hpp"

#include <qapplication.h>
#include <qboxlayout.h>
#include <qcolordialog.h>
#include <qcombobox.h>
#include <qdialogbuttonbox.h>
#include <qdir.h>
#include <qdockwidget.h>
#include <qevent.h>
#include <qfile.h>
#include <qfiledialog.h>
#include <qfileinfo.h>
#include <qfontdatabase.h>
#include <qformlayout.h>
#include <qicon.h>
#include <qinputdialog.h>
#include <qlabel.h>
#include <qlineedit.h>
#include <qlistwidget.h>
#include <qmenu.h>
#include <qmenubar.h>
#include <qmessagebox.h>
#include <qpixmap.h>
#include <qplaintextedit.h>
#include <qstackedwidget.h>
#include <qstatusbar.h>
#include <qtabwidget.h>

namespace
{
    QString to_qstring( const std::filesystem::path& path )
    {
        return QString::fromStdWString( path.wstring() );
    }

    // Shows a wait cursor and a status message while a long operation runs on this thread
    class BusyScope
    {
    public:
        BusyScope( QMainWindow& window, const QString& message ) : _window { window }
        {
            QApplication::setOverrideCursor( Qt::WaitCursor );
            _window.statusBar()->showMessage( message );
            QApplication::processEvents( QEventLoop::ExcludeUserInputEvents );
        }
        ~BusyScope()
        {
            _window.statusBar()->clearMessage();
            QApplication::restoreOverrideCursor();
        }

    private:
        QMainWindow& _window;
    };

    // A guess for the technique of a file, from its name
    QString guess_technique( const std::filesystem::path& filepath, const QStringList& techniques )
    {
        const auto name = to_qstring( filepath.filename() ).toLower();
        for( const auto& technique : techniques )
        {
            if( name.contains( technique.toLower() ) )
            {
                return technique;
            }
        }
        if( name.contains( "xrf" ) ) return "XRF";
        if( name.contains( "icp" ) || name.contains( "la-" ) || name.contains( "la_" ) ) return "LA-ICP-MS";
        if( name.contains( "raman" ) ) return "Raman";
        if( name.contains( "ftir" ) || name.contains( "ir_" ) ) return "FTIR";
        if( name.contains( "sims" ) ) return "SIMS";
        return techniques.isEmpty() ? QString { "Technique 1" } : techniques.front();
    }
}

namespace
{
    // Shows JSON text read-only
    void show_json( QWidget* parent, const QString& title, const nlohmann::json& json )
    {
        auto dialog = QDialog { parent };
        dialog.setWindowTitle( title );
        dialog.resize( 560, 640 );
        auto text = new QPlainTextEdit { QString::fromStdString( json.dump( 1 ) ) };
        text->setReadOnly( true );
        text->setFont( QFontDatabase::systemFont( QFontDatabase::FixedFont ) );
        auto buttons = new QDialogButtonBox { QDialogButtonBox::Close };
        auto layout = new QVBoxLayout { &dialog };
        layout->addWidget( text, 1 );
        layout->addWidget( buttons );
        QObject::connect( buttons, &QDialogButtonBox::rejected, &dialog, &QDialog::reject );
        dialog.exec();
    }

    // Methods (plan section 4.5): the values used last of every dialog plus alignment and
    // display values, saved under a name, applied, or shared as a file
    void populate_methods_menu( QMenu& menu, QWidget* parent, Project* project )
    {
        menu.clear();

        menu.addAction( "Save Current Settings as Method...", parent, [parent]
        {
            auto accepted = false;
            const auto name = QInputDialog::getText( parent, "Save Method", "Name:", QLineEdit::Normal, "", &accepted ).trimmed();
            if( !accepted || name.isEmpty() )
            {
                return;
            }
            const auto names = Settings::method_names();
            if( std::find( names.begin(), names.end(), name.toStdString() ) != names.end()
                && QMessageBox::question( parent, "Save Method", QString { "Replace the method '%1'?" }.arg( name ) ) != QMessageBox::Yes )
            {
                return;
            }
            Settings::save_method( name.toStdString(), Settings::current_method() );
        } );

        const auto names = Settings::method_names();
        auto apply_menu = menu.addMenu( "Apply Method" );
        auto export_menu = menu.addMenu( "Export Method" );
        auto delete_menu = menu.addMenu( "Delete Method" );
        for( const auto& name : names )
        {
            const auto label = QString::fromStdString( name );
            apply_menu->addAction( label, parent, [parent, name, label]
            {
                const auto method = Settings::method( name );
                if( !method || QMessageBox::question( parent, "Apply Method",
                    QString { "Use the settings of '%1' from now on?\n\nDialogs opened afterwards start with its values; the plot grouping and "
                              "alignment options apply to projects opened or samples added afterwards. Your current settings are replaced: "
                              "save them as a method first to keep them." }.arg( label ) ) != QMessageBox::Yes )
                {
                    return;
                }
                if( !Settings::apply_method( *method ) )
                {
                    QMessageBox::warning( parent, "Apply Method", "The method could not be read." );
                }
            } );
            export_menu->addAction( label, parent, [parent, name, label]
            {
                const auto method = Settings::method( name );
                const auto filepath = QFileDialog::getSaveFileName( parent, "Export Method...", label + ".miamethod.json", "*.json" );
                if( !method || filepath.isEmpty() )
                {
                    return;
                }
                auto file = QFile { filepath };
                const auto text = method->dump( 2 );
                if( !file.open( QFile::WriteOnly ) || file.write( text.data(), static_cast<qint64>( text.size() ) ) != static_cast<qint64>( text.size() ) )
                {
                    QMessageBox::critical( parent, "Export Method...", "The file could not be written." );
                }
            } );
            delete_menu->addAction( label, parent, [parent, name, label]
            {
                if( QMessageBox::question( parent, "Delete Method", QString { "Delete the method '%1'?" }.arg( label ) ) == QMessageBox::Yes )
                {
                    Settings::remove_method( name );
                }
            } );
        }
        apply_menu->setEnabled( !names.empty() );
        export_menu->setEnabled( !names.empty() );
        delete_menu->setEnabled( !names.empty() );

        menu.addAction( "Import Method...", parent, [parent]
        {
            const auto filepath = QFileDialog::getOpenFileName( parent, "Import Method...", "", "*.json" );
            if( filepath.isEmpty() )
            {
                return;
            }
            auto file = QFile { filepath };
            const auto method = file.open( QFile::ReadOnly ) ? nlohmann::json::parse( file.readAll().toStdString(), nullptr, false ) : nlohmann::json {};
            if( !Settings::is_method( method ) )
            {
                QMessageBox::critical( parent, "Import Method...", "This file is not a MIA method." );
                return;
            }
            auto name = QFileInfo { filepath }.fileName();
            name.remove( ".miamethod.json" ).remove( ".json" );
            auto accepted = false;
            name = QInputDialog::getText( parent, "Import Method", "Name:", QLineEdit::Normal, name, &accepted ).trimmed();
            if( accepted && !name.isEmpty() )
            {
                Settings::save_method( name.toStdString(), method );
            }
        } );

        menu.addSeparator();
        auto history_action = menu.addAction( "Project History...", parent, [parent, project]
        {
            if( project )
            {
                show_json( parent, "Project History", project->history() );
            }
        } );
        history_action->setEnabled( project != nullptr );
        history_action->setToolTip( "The settings of every embedding, segmentation and other dialog accepted in this project" );
    }
}

ProjectWindow::ProjectWindow() : QMainWindow {}
{
    _placeholder = new QLabel { "Use File > New Project from Dataset or File > Open Project to start." };
    _placeholder->setAlignment( Qt::AlignCenter );

    _tabs = new QTabWidget {};
    _tabs->setDocumentMode( true );

    _central = new QStackedWidget {};
    _central->addWidget( _placeholder );
    _central->addWidget( _tabs );
    this->setCentralWidget( _central );

    // Sample list
    _sample_list = new QListWidget {};
    _sample_list->setContextMenuPolicy( Qt::CustomContextMenu );
    _sample_list->setToolTip( "Ticked samples are shown in the views. Double-click to rename, right-click for more." );
    QObject::connect( _sample_list, &QListWidget::customContextMenuRequested, this, &ProjectWindow::show_sample_menu );
    QObject::connect( _sample_list, &QListWidget::itemChanged, this, [this] ( QListWidgetItem* item )
    {
        if( _refreshing_samples || !_project )
        {
            return;
        }
        const auto sample_index = _sample_list->row( item );
        _project->update_sample_visible( static_cast<uint32_t>( sample_index ), item->checkState() == Qt::Checked );
    } );
    QObject::connect( _sample_list, &QListWidget::itemDoubleClicked, this, [this] ( QListWidgetItem* item )
    {
        this->rename_sample( _sample_list->row( item ) );
    } );

    auto dock = new QDockWidget { "Samples" };
    dock->setObjectName( "samples" );
    dock->setFeatures( QDockWidget::DockWidgetMovable | QDockWidget::DockWidgetFloatable );
    dock->setWidget( _sample_list );
    this->addDockWidget( Qt::LeftDockWidgetArea, dock );
    this->resizeDocks( { dock }, { 220 }, Qt::Horizontal );

    // Menus
    auto file_menu = this->menuBar()->addMenu( "File" );
    file_menu->addAction( "New Project from Dataset...", this, [this] { this->new_project_from_dataset(); } );
    file_menu->addAction( "Open Project...", this, [this] { this->open_project(); } );
    file_menu->addSeparator();
    auto save_action = file_menu->addAction( "Save Project", this, [this] { this->save_project(); } );
    save_action->setShortcut( QKeySequence::Save );
    file_menu->addAction( "Save Project As...", this, [this] { this->save_project_as(); } );
    file_menu->addSeparator();
    file_menu->addAction( "Exit", this, &QWidget::close );

    auto samples_menu = this->menuBar()->addMenu( "Samples" );
    samples_menu->addAction( "Add Sample...", this, [this] { this->add_sample(); } );
    samples_menu->addAction( "Add Technique to Selected Sample...", this, [this] { this->add_measurement(); } );
    samples_menu->addSeparator();
    samples_menu->addAction( "Arrange Samples...", this, [this] { this->arrange_samples(); } );
    samples_menu->addAction( "Remove Selected Sample", this, [this] { this->remove_sample(); } );

    auto methods_menu = this->menuBar()->addMenu( "Methods" );
    QObject::connect( methods_menu, &QMenu::aboutToShow, this, [this, methods_menu] { populate_methods_menu( *methods_menu, this, _project.get() ); } );

    // Accepted dialogs go into the open project's history
    DialogSettings::accepted = [this] ( const std::string& group, const nlohmann::json& values )
    {
        if( _project )
        {
            _project->record( group, values );
        }
    };

    this->refresh_title();
    this->statusBar();
}

ProjectWindow::~ProjectWindow()
{
    DialogSettings::accepted = nullptr;
    this->close_project();
}

Project* ProjectWindow::project() const noexcept
{
    return _project.get();
}

// ----- Project lifetime ----- //

void ProjectWindow::set_project( std::unique_ptr<Project> project )
{
    this->close_project();
    _project = std::move( project );
    if( !_project )
    {
        EmbeddingCreator::database_registry = nullptr;
        this->refresh_samples();
        this->refresh_title();
        return;
    }

    EmbeddingCreator::database_registry = &_project->databases();

    QObject::connect( _project.get(), &Project::databases_about_to_change, this, &ProjectWindow::clear_workspaces );
    QObject::connect( _project.get(), &Project::databases_changed, this, &ProjectWindow::create_workspaces );
    // Queued: a tick in the sample list changes the samples, and the list must not be rebuilt
    // while it is still handling that tick
    QObject::connect( _project.get(), &Project::samples_changed, this, &ProjectWindow::refresh_samples, Qt::QueuedConnection );
    QObject::connect( _project.get(), &Project::modified_changed, this, &ProjectWindow::refresh_title );

    this->create_workspaces();
    this->refresh_samples();
    this->refresh_title();
}

void ProjectWindow::close_project()
{
    this->clear_workspaces();
    if( _project )
    {
        QObject::disconnect( _project.get(), nullptr, this, nullptr );
        _project.reset();
    }
    EmbeddingCreator::database_registry = nullptr;
}

bool ProjectWindow::confirm_close_project()
{
    if( !_project || !_project->is_modified() )
    {
        return true;
    }
    const auto answer = QMessageBox::question( this, "Close Project",
        QString { "Save the changes to '%1'?" }.arg( _project->display_name() ),
        QMessageBox::Save | QMessageBox::Discard | QMessageBox::Cancel );
    if( answer == QMessageBox::Cancel )
    {
        return false;
    }
    if( answer == QMessageBox::Save )
    {
        return this->save_project();
    }
    return true;
}

void ProjectWindow::closeEvent( QCloseEvent* event )
{
    if( !this->confirm_close_project() )
    {
        event->ignore();
        return;
    }
    this->close_project();
    event->accept();
}

bool ProjectWindow::new_project_from_dataset( QSharedPointer<Dataset> dataset, const std::filesystem::path& filepath )
{
    if( !this->confirm_close_project() )
    {
        return false;
    }

    auto path = filepath;
    if( !dataset )
    {
        dataset = DatasetImporter::execute_dialog( &path );
        if( !dataset )
        {
            return false;
        }
    }
    // Before a particle list becomes a block: its gap filling must not treat particles as neighbours
    MissingValuesDialog::execute( dataset );

    auto particles = 0u;
    if( !dataset->spatial_metadata() )
    {
        particles = dataset->element_count();
        if( !( dataset = Project::particle_block( *dataset ) ) )
        {
            QMessageBox::critical( this, "New Project", "The dataset has no image dimensions and could not be read as a particle list." );
            return false;
        }
    }

    auto sample_name = path.empty() ? dataset->identifier() : to_qstring( path.stem() );
    auto technique = guess_technique( path, {} );
    if( !this->ask_measurement_details( "New Project", path, &sample_name, technique, {} ) )
    {
        return false;
    }

    auto project = std::make_unique<Project>();
    auto data = Project::NewMeasurement {};
    data.source = dataset;
    data.alignment = project->align_channels( technique, *dataset );
    data.measurement.technique = technique;
    data.measurement.source_path = to_qstring( path );
    data.particles = particles;

    {
        auto busy = BusyScope { *this, "Creating project..." };
        if( !project->add_sample( sample_name, std::move( data ) ) )
        {
            QMessageBox::critical( this, "New Project", "Creating the project failed. See the console for details." );
            return false;
        }
    }

    this->close_project();
    this->set_project( std::move( project ) );
    return true;
}

bool ProjectWindow::open_project( const std::filesystem::path& filepath )
{
    if( !this->confirm_close_project() )
    {
        return false;
    }

    auto path = filepath;
    if( path.empty() )
    {
        const auto directory = QString::fromStdString( Settings::value( "project_directory", "" ).get<std::string>() );
        const auto selected = QFileDialog::getOpenFileName( this, "Open Project", directory, "MIA projects (*.miaproj)" );
        if( selected.isEmpty() )
        {
            return false;
        }
        path = std::filesystem::path { selected.toStdWString() };
    }

    // Release the current project's files first
    this->close_project();

    auto error = QString {};
    auto project = std::unique_ptr<Project> {};
    {
        auto busy = BusyScope { *this, "Opening project..." };
        project = Project::open( path, &error );
    }
    if( !project )
    {
        QMessageBox::critical( this, "Open Project", error.isEmpty() ? QString { "The project could not be opened." } : error );
        this->set_project( nullptr );
        return false;
    }

    Settings::update_value( "project_directory", to_qstring( path.parent_path().parent_path() ).toStdString() );
    this->set_project( std::move( project ) );
    return true;
}

bool ProjectWindow::save_project()
{
    if( !_project )
    {
        return false;
    }
    if( !_project->is_saved() )
    {
        return this->save_project_as();
    }

    auto busy = BusyScope { *this, "Saving project..." };
    if( !_project->save() )
    {
        QMessageBox::critical( this, "Save Project", "Saving the project failed. See the console for details." );
        return false;
    }
    return true;
}

bool ProjectWindow::save_project_as()
{
    if( !_project )
    {
        return false;
    }
    if( _project->is_saved() )
    {
        QMessageBox::information( this, "Save Project As",
            QString { "This project is stored in '%1'. To move or copy it, close MIA and copy that folder." }.arg( to_qstring( _project->directory() ) ) );
        return false;
    }

    const auto start = QString::fromStdString( Settings::value( "project_directory", "" ).get<std::string>() );
    const auto selected = QFileDialog::getExistingDirectory( this, "Choose an empty folder for the project", start );
    if( selected.isEmpty() )
    {
        return false;
    }

    const auto directory = QDir { selected };
    if( directory.exists( Project::project_filename ) )
    {
        if( QMessageBox::question( this, "Save Project As", "This folder already holds a project. Replace it?" ) != QMessageBox::Yes )
        {
            return false;
        }
    }
    else if( !directory.isEmpty() )
    {
        if( QMessageBox::question( this, "Save Project As", "This folder is not empty. Save the project into it anyway?" ) != QMessageBox::Yes )
        {
            return false;
        }
    }

    auto busy = BusyScope { *this, "Saving project..." };
    if( !_project->save( std::filesystem::path { selected.toStdWString() } ) )
    {
        QMessageBox::critical( this, "Save Project", "Saving the project failed. See the console for details." );
        return false;
    }

    auto parent = directory;
    parent.cdUp();
    Settings::update_value( "project_directory", parent.absolutePath().toStdString() );
    this->refresh_title();
    return true;
}

// ----- Samples ----- //

bool ProjectWindow::ask_measurement_details( const QString& title, const std::filesystem::path& filepath, QString* sample_name, QString& technique, const QStringList& techniques )
{
    auto dialog = QDialog { this };
    dialog.setWindowTitle( title );

    auto layout = new QFormLayout { &dialog };
    if( !filepath.empty() )
    {
        auto file_label = new QLabel { to_qstring( filepath.filename() ) };
        file_label->setToolTip( to_qstring( filepath ) );
        layout->addRow( "File", file_label );
    }

    QLineEdit* name_edit = nullptr;
    if( sample_name )
    {
        name_edit = new QLineEdit { *sample_name };
        layout->addRow( "Sample name", name_edit );
    }

    auto technique_combobox = new QComboBox {};
    technique_combobox->setEditable( true );
    technique_combobox->addItems( techniques );
    technique_combobox->setCurrentText( technique );
    technique_combobox->setToolTip( "Files of the same technique share their channels. Type a new name for a new technique." );
    layout->addRow( "Technique", technique_combobox );

    auto buttons = new QDialogButtonBox { QDialogButtonBox::Ok | QDialogButtonBox::Cancel };
    QObject::connect( buttons, &QDialogButtonBox::accepted, &dialog, &QDialog::accept );
    QObject::connect( buttons, &QDialogButtonBox::rejected, &dialog, &QDialog::reject );
    layout->addRow( buttons );

    while( true )
    {
        if( dialog.exec() != QDialog::Accepted )
        {
            return false;
        }
        const auto chosen_technique = technique_combobox->currentText().trimmed();
        const auto chosen_name = name_edit ? name_edit->text().trimmed() : QString {};
        if( chosen_technique.isEmpty() || ( name_edit && chosen_name.isEmpty() ) )
        {
            QMessageBox::information( this, title, "Please enter a name." );
            continue;
        }
        technique = chosen_technique;
        if( sample_name )
        {
            *sample_name = chosen_name;
        }
        return true;
    }
}

void ProjectWindow::add_sample()
{
    if( !_project )
    {
        this->new_project_from_dataset();
        return;
    }
    if( !_project->is_saved() )
    {
        QMessageBox::information( this, "Add Sample",
            "A project with several samples keeps its data on disk, in a folder of its own. Please choose a folder for the project first." );
        if( !this->save_project_as() )
        {
            return;
        }
    }

    auto path = std::filesystem::path {};
    auto dataset = DatasetImporter::execute_dialog( &path );
    if( !dataset )
    {
        return;
    }

    const auto techniques = _project->technique_names();
    auto sample_name = path.empty() ? dataset->identifier() : to_qstring( path.stem() );
    auto technique = guess_technique( path, techniques );
    if( !this->ask_measurement_details( "Add Sample", path, &sample_name, technique, techniques ) )
    {
        return;
    }

    // Before a particle list becomes a block: its gap filling must not treat particles as neighbours
    MissingValuesDialog::execute( dataset );

    auto particles = 0u;
    if( !dataset->spatial_metadata() )
    {
        particles = dataset->element_count();
        if( !( dataset = Project::particle_block( *dataset ) ) )
        {
            QMessageBox::critical( this, "Add Sample", "The dataset has no image dimensions and could not be read as a particle list." );
            return;
        }
    }

    const auto technique_index = _project->technique_index( technique );
    const auto existing = technique_index ? _project->technique( *technique_index ).channels : std::vector<channel_alignment::ProjectChannel> {};
    const auto alignment = ChannelAlignmentDialog::review( existing, _project->align_channels( technique, *dataset ), QString { "Channels of %1 (%2)" }.arg( sample_name, technique ) );
    if( !alignment )
    {
        return;
    }

    auto data = Project::NewMeasurement {};
    data.source = dataset;
    data.alignment = *alignment;
    data.measurement.technique = technique;
    data.measurement.source_path = to_qstring( path );
    data.particles = particles;

    auto busy = BusyScope { *this, "Adding sample..." };
    if( !_project->add_sample( sample_name, std::move( data ) ) )
    {
        QMessageBox::critical( this, "Add Sample", "Adding the sample failed. See the console for details." );
    }
}

void ProjectWindow::add_measurement( int sample_index )
{
    if( !_project )
    {
        return;
    }
    if( sample_index < 0 )
    {
        sample_index = this->selected_sample();
    }
    if( sample_index < 0 )
    {
        if( _project->sample_count() == 1 )
        {
            sample_index = 0;
        }
        else
        {
            QMessageBox::information( this, "Add Technique", "Select a sample in the list first." );
            return;
        }
    }
    const auto sample = _project->sample_layout()->sample( static_cast<uint32_t>( sample_index ) );

    auto path = std::filesystem::path {};
    auto dataset = DatasetImporter::execute_dialog( &path );
    if( !dataset )
    {
        return;
    }
    if( sample.particles > 0 )
    {
        // Another technique of a particle sample must list the same particles in the same order
        if( dataset->spatial_metadata() )
        {
            QMessageBox::critical( this, "Add Technique", QString { "%1 is a particle list. Its other techniques must be particle lists too (a table without x/y columns), one row per particle." }.arg( sample.name ) );
            return;
        }
        if( dataset->element_count() != sample.particles )
        {
            QMessageBox::critical( this, "Add Technique", QString { "%1 has %2 particles, but the new data has %3 rows. Another technique of a particle sample must list the same particles in the same order." }
                .arg( sample.name ).arg( sample.particles ).arg( dataset->element_count() ) );
            return;
        }
    }
    else if( !dataset->spatial_metadata() )
    {
        QMessageBox::critical( this, "Add Technique", QString { "The dataset has no image dimensions, but %1 is an image sample." }.arg( sample.name ) );
        return;
    }

    // Techniques this sample does not have yet
    auto techniques = QStringList {};
    for( const auto& name : _project->technique_names() )
    {
        if( !_project->measurement( static_cast<uint32_t>( sample_index ), name ) )
        {
            techniques.append( name );
        }
    }
    auto technique = guess_technique( path, techniques );
    if( _project->measurement( static_cast<uint32_t>( sample_index ), technique ) )
    {
        technique = QString { "Technique %1" }.arg( _project->technique_count() + 1 );
    }
    while( true )
    {
        if( !this->ask_measurement_details( QString { "Add Technique to %1" }.arg( sample.name ), path, nullptr, technique, techniques ) )
        {
            return;
        }
        if( !_project->measurement( static_cast<uint32_t>( sample_index ), technique ) )
        {
            break;
        }
        QMessageBox::information( this, "Add Technique", QString { "%1 already has a measurement of %2." }.arg( sample.name, technique ) );
    }

    MissingValuesDialog::execute( dataset );

    // Spatial alignment onto the sample's pixel grid; particles map one to one, never aligned
    auto transform = QTransform {};
    auto resampling = Project::Resampling::eBilinear;
    auto align = true;
    if( sample.particles > 0 )
    {
        if( !( dataset = Project::particle_block( *dataset, vec2<uint32_t> { sample.width, sample.height } ) ) )
        {
            QMessageBox::critical( this, "Add Technique", "The particle list could not be read." );
            return;
        }
        align = false;
    }
    const auto spatial_metadata = dataset->spatial_metadata();
    if( align && spatial_metadata->width == sample.width && spatial_metadata->height == sample.height )
    {
        align = QMessageBox::question( this, "Add Technique",
            "The new data has the same number of pixels as the sample. Align it anyway (for example if it is shifted or rotated)?",
            QMessageBox::Yes | QMessageBox::No, QMessageBox::No ) == QMessageBox::Yes;
    }
    if( align )
    {
        const auto overview = _project->sample_overview( static_cast<uint32_t>( sample_index ) );
        if( !overview )
        {
            QMessageBox::critical( this, "Add Technique", "The sample has no reference data to align to." );
            return;
        }

        auto dialog = DatasetAlignmentDialog { dataset, overview };
        dialog.setWindowTitle( QString { "Align %1 onto %2 (right-click: options, Confirm Alignment)" }.arg( technique, sample.name ) );
        dialog.update_compute_aligned( false );
        if( Settings::value( "alignment_resampling", "bilinear" ).get<std::string>() == "nearest" )
        {
            dialog.update_interpolation_mode( DatasetAlignmentDialog::InterpolationMode::eNearestNeighbor );
        }
        dialog.resize( 1600, 900 );
        if( dialog.exec() != QDialog::Accepted )
        {
            return;
        }

        transform = Project::corner_to_centre( dialog.pixel_transform() );
        resampling = dialog.interpolation_mode() == DatasetAlignmentDialog::InterpolationMode::eNearestNeighbor ? Project::Resampling::eNearest : Project::Resampling::eBilinear;
        Settings::update_value( "alignment_resampling", resampling == Project::Resampling::eNearest ? "nearest" : "bilinear" );
        if( !transform.isInvertible() || !transform.isAffine() )
        {
            QMessageBox::critical( this, "Add Technique", "The alignment is not a valid affine transform." );
            return;
        }
    }

    const auto technique_index = _project->technique_index( technique );
    const auto existing = technique_index ? _project->technique( *technique_index ).channels : std::vector<channel_alignment::ProjectChannel> {};
    const auto alignment = ChannelAlignmentDialog::review( existing, _project->align_channels( technique, *dataset ), QString { "Channels of %1 (%2)" }.arg( sample.name, technique ) );
    if( !alignment )
    {
        return;
    }

    auto data = Project::NewMeasurement {};
    data.sample_id = sample.id;
    data.source = dataset;
    data.alignment = *alignment;
    data.measurement.technique = technique;
    data.measurement.source_path = to_qstring( path );
    data.measurement.transform = transform;
    data.measurement.resampling = resampling;

    auto busy = BusyScope { *this, "Adding technique..." };
    if( !_project->add_measurement( std::move( data ) ) )
    {
        QMessageBox::critical( this, "Add Technique", "Adding the technique failed. See the console for details." );
    }
}

void ProjectWindow::remove_sample( int sample_index )
{
    if( !_project )
    {
        return;
    }
    if( sample_index < 0 )
    {
        sample_index = this->selected_sample();
    }
    if( sample_index < 0 )
    {
        QMessageBox::information( this, "Remove Sample", "Select a sample in the list first." );
        return;
    }
    if( _project->sample_count() <= 1 )
    {
        QMessageBox::information( this, "Remove Sample", "A project needs at least one sample." );
        return;
    }

    const auto& sample = _project->sample_layout()->sample( static_cast<uint32_t>( sample_index ) );
    const auto answer = QMessageBox::question( this, "Remove Sample",
        QString { "Remove '%1' and its data from the project? Its source files are not touched. Views are reset." }.arg( sample.name ) );
    if( answer != QMessageBox::Yes )
    {
        return;
    }

    auto busy = BusyScope { *this, "Removing sample..." };
    if( !_project->remove_sample( static_cast<uint32_t>( sample_index ) ) )
    {
        QMessageBox::critical( this, "Remove Sample", "Removing the sample failed. See the console for details." );
    }
}

void ProjectWindow::rename_sample( int sample_index )
{
    if( !_project || sample_index < 0 || static_cast<uint32_t>( sample_index ) >= _project->sample_count() )
    {
        return;
    }
    auto accepted = false;
    const auto current = _project->sample_layout()->sample( static_cast<uint32_t>( sample_index ) ).name;
    const auto name = QInputDialog::getText( this, "Rename Sample", "Name:", QLineEdit::Normal, current, &accepted ).trimmed();
    if( accepted && !name.isEmpty() && name != current )
    {
        _project->rename_sample( static_cast<uint32_t>( sample_index ), name );
    }
}

void ProjectWindow::arrange_samples()
{
    if( !_project || _project->sample_count() < 2 )
    {
        return;
    }
    auto accepted = false;
    const auto columns = QInputDialog::getInt( this, "Arrange Samples", "Samples per row (0 = automatic):",
        static_cast<int>( _project->columns() ), 0, static_cast<int>( _project->sample_count() ), 1, &accepted );
    if( !accepted || static_cast<uint32_t>( columns ) == _project->columns() )
    {
        return;
    }
    if( !_project->is_saved() )
    {
        QMessageBox::information( this, "Arrange Samples", "Please save the project first." );
        return;
    }

    auto busy = BusyScope { *this, "Arranging samples..." };
    if( !_project->rearrange( static_cast<uint32_t>( columns ) ) )
    {
        QMessageBox::critical( this, "Arrange Samples", "Arranging the samples failed. See the console for details." );
    }
}

int ProjectWindow::selected_sample() const
{
    const auto row = _sample_list->currentRow();
    return ( _project && row >= 0 && static_cast<uint32_t>( row ) < _project->sample_count() ) ? row : -1;
}

void ProjectWindow::show_sample_menu( const QPoint& position )
{
    if( !_project )
    {
        return;
    }
    const auto item = _sample_list->itemAt( position );
    const auto sample_index = item ? _sample_list->row( item ) : -1;

    auto menu = QMenu {};
    if( sample_index >= 0 )
    {
        menu.addAction( "Rename...", [this, sample_index] { this->rename_sample( sample_index ); } );
        menu.addAction( "Colour...", [this, sample_index]
        {
            const auto& sample = _project->sample_layout()->sample( static_cast<uint32_t>( sample_index ) );
            const auto color = QColorDialog::getColor( sample.color.qcolor(), this, "Sample Colour" );
            if( color.isValid() )
            {
                _project->update_sample_color( static_cast<uint32_t>( sample_index ), vec4<float> {
                    static_cast<float>( color.redF() ), static_cast<float>( color.greenF() ), static_cast<float>( color.blueF() ), 1.0f } );
            }
        } );
        menu.addAction( "Add Technique...", [this, sample_index] { this->add_measurement( sample_index ); } );
        menu.addSeparator();
        menu.addAction( "Show Only This Sample", [this, sample_index]
        {
            for( uint32_t i = 0; i < _project->sample_count(); ++i )
            {
                _project->update_sample_visible( i, static_cast<int>( i ) == sample_index );
            }
        } );
        menu.addAction( "Show All Samples", [this]
        {
            for( uint32_t i = 0; i < _project->sample_count(); ++i )
            {
                _project->update_sample_visible( i, true );
            }
        } );
        menu.addSeparator();
        menu.addAction( "Remove...", [this, sample_index] { this->remove_sample( sample_index ); } );
    }
    else
    {
        menu.addAction( "Add Sample...", [this] { this->add_sample(); } );
    }
    menu.exec( _sample_list->viewport()->mapToGlobal( position ) );
}

// ----- Views ----- //

void ProjectWindow::create_workspaces()
{
    this->clear_workspaces();
    if( !_project )
    {
        _central->setCurrentWidget( _placeholder );
        return;
    }

    for( uint32_t technique_index = 0; technique_index < _project->technique_count(); ++technique_index )
    {
        auto database = _project->database( technique_index );
        if( !database )
        {
            continue;
        }

        // Queued: the request comes from a view's context menu, and adding a technique may replace
        // that view while its menu is still on the stack
        QObject::connect( database, &Database::request_additional_dataset_import, this, [this] { this->add_measurement(); }, Qt::QueuedConnection );

        auto workspace = new Workspace { *database };
        const auto& technique = _project->technique( technique_index );
        _tabs->addTab( workspace, technique.name );
        _tabs->setTabToolTip( _tabs->count() - 1, QString { "%1 channels" }.arg( technique.channels.size() ) );
        _workspaces.push_back( workspace );
    }
    _central->setCurrentWidget( _workspaces.empty() ? static_cast<QWidget*>( _placeholder ) : static_cast<QWidget*>( _tabs ) );
}

void ProjectWindow::clear_workspaces()
{
    // Workspaces refer to databases, so they must go before the databases do
    while( _tabs->count() > 0 )
    {
        auto widget = _tabs->widget( 0 );
        _tabs->removeTab( 0 );
        delete widget;
    }
    _workspaces.clear();
    _central->setCurrentWidget( _placeholder );
}

void ProjectWindow::refresh_samples()
{
    _refreshing_samples = true;
    const auto current = _sample_list->currentRow();
    _sample_list->clear();

    if( _project )
    {
        const auto layout = _project->sample_layout();
        for( uint32_t sample_index = 0; sample_index < layout->sample_count(); ++sample_index )
        {
            const auto& sample = layout->sample( sample_index );

            auto techniques = QStringList {};
            for( const auto& measurement : _project->measurements( sample_index ) )
            {
                techniques.append( measurement.technique );
            }

            auto pixmap = QPixmap { 14, 14 };
            pixmap.fill( sample.color.qcolor() );

            auto item = new QListWidgetItem { QIcon { pixmap }, sample.name };
            item->setToolTip( ( sample.particles > 0 ? QString { "%1 particles" }.arg( sample.particles ) : QString { "%1 x %2 pixels" }.arg( sample.width ).arg( sample.height ) )
                + "\n" + techniques.join( ", " ) );
            item->setFlags( item->flags() | Qt::ItemIsUserCheckable );
            item->setCheckState( sample.visible ? Qt::Checked : Qt::Unchecked );
            _sample_list->addItem( item );
        }
        if( current >= 0 && current < _sample_list->count() )
        {
            _sample_list->setCurrentRow( current );
        }
    }
    _refreshing_samples = false;
}

void ProjectWindow::refresh_title()
{
    auto title = QString { config::application_display_name } + " - v" + config::application_version_string;
    if( _project )
    {
        title += " - " + _project->display_name() + ( _project->is_modified() ? " *" : "" );
    }
    this->setWindowTitle( title );
}
