#pragma once
#include <filesystem>
#include <memory>

#include <qmainwindow.h>
#include <qsharedpointer.h>

class Dataset;
class Project;
class QLabel;
class QListWidget;
class QListWidgetItem;
class QStackedWidget;
class QTabWidget;
class Workspace;

// Main window: a project's samples in a list on the left, one tab per technique (each with MIA's
// usual set of viewers) and the menus to add samples and techniques, open and save projects.
class ProjectWindow : public QMainWindow
{
    Q_OBJECT
public:
    ProjectWindow();
    ~ProjectWindow() override;

    // Starts a project from a single dataset, as MIA did before projects existed.
    bool new_project_from_dataset( QSharedPointer<Dataset> dataset = nullptr, const std::filesystem::path& filepath = {} );
    bool open_project( const std::filesystem::path& filepath = {} );
    bool save_project();
    bool save_project_as();

    void add_sample();
    void add_measurement( int sample_index = -1 );
    void remove_sample( int sample_index = -1 );
    void rename_sample( int sample_index );
    void arrange_samples();

    Project* project() const noexcept;

private:
    void closeEvent( QCloseEvent* event ) override;

    // Asks to save a modified project; false if the user cancelled
    bool confirm_close_project();
    void close_project();
    void set_project( std::unique_ptr<Project> project );

    void create_workspaces();
    void clear_workspaces();
    void refresh_samples();
    void refresh_title();

    int selected_sample() const;
    void show_sample_menu( const QPoint& position );

    // Asks for the technique of a new file (and the sample name for a new sample)
    bool ask_measurement_details( const QString& title, const std::filesystem::path& filepath, QString* sample_name, QString& technique, const QStringList& techniques );

    std::unique_ptr<Project> _project;

    QStackedWidget* _central = nullptr;
    QLabel* _placeholder = nullptr;
    QTabWidget* _tabs = nullptr;
    QListWidget* _sample_list = nullptr;
    std::vector<Workspace*> _workspaces;
    bool _refreshing_samples = false;
};
