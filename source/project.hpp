#pragma once
#include "channel_alignment.hpp"
#include "dataset.hpp"
#include "sample_layout.hpp"

#include <filesystem>
#include <map>
#include <optional>

#include <qobject.h>
#include <qsharedpointer.h>
#include <qtransform.h>

class Database;
class Segmentation;

// A multi-sample project (plan section 4).
//
// - Samples sit side by side on one canvas (see SampleLayout).
// - A technique (for example LA-ICP-MS or XRF) has one list of project channels and one data
//   store for the whole canvas: a float32 matrix, pixel by pixel, NaN where nothing was measured.
//   Its dataset is a TensorDataset<float> over that matrix, with a Database of its own.
// - All techniques share one segmentation, so a segment means the same pixels everywhere.
// - A measurement is one technique's file for one sample. The sample's first measurement defines
//   its pixel grid ("reference"); later ones are aligned onto it with an affine transform and
//   resampled.
//
// A project without a folder keeps its data in memory (as MIA did before); a saved project keeps
// it in memory-mapped .npy files in its folder, next to project.miaproj and segmentation.mia.
class Project : public QObject
{
    Q_OBJECT
public:
    enum class Resampling { eNearest, eBilinear };

    struct Measurement
    {
        QString technique;
        bool reference = false;                 // defines the sample's pixel grid
        QString source_path;
        uint32_t source_width = 0;
        uint32_t source_height = 0;
        QTransform transform;                   // source pixel centres -> sample pixel centres
        Resampling resampling = Resampling::eBilinear;
        std::vector<int32_t> channel_map;       // per project channel: source channel, -1 if missing
    };

    struct Technique
    {
        QString name;
        std::vector<channel_alignment::ProjectChannel> channels;
        channel_alignment::Options options;
        QString store_filename;                 // relative to the project folder
        QSharedPointer<TensorDataset<float>> dataset;
    };

    // Data for a new measurement, ready to be written into the store
    struct NewMeasurement
    {
        uint32_t sample_id = 0;
        QSharedPointer<Dataset> source;
        Measurement measurement;
        channel_alignment::Alignment alignment;  // matched against the technique's channels
        uint32_t particles = 0;                  // add_sample: the source is a particle block of this many particles
    };

    // A particle list (a dataset without image dimensions, one element per particle) as a block of
    // `size` elements, filled row by row: particle i becomes element i, the elements after the last
    // particle are NaN. Without `size` the block is about square. nullptr if it does not fit.
    static QSharedPointer<Dataset> particle_block( const Dataset& particles, std::optional<vec2<uint32_t>> size = std::nullopt );

    static constexpr auto project_filename = "project.miaproj";
    static constexpr auto segmentation_filename = "segmentation.mia";

    Project();
    ~Project() override;

    // ----- Queries ----- //

    const std::filesystem::path& directory() const noexcept;
    bool is_saved() const noexcept;
    bool is_modified() const noexcept;
    QString display_name() const;

    QSharedPointer<SampleLayout> sample_layout() const noexcept;
    QSharedPointer<Segmentation> segmentation() const noexcept;

    uint32_t sample_count() const noexcept;
    uint32_t technique_count() const noexcept;
    const Technique& technique( uint32_t technique_index ) const;
    std::optional<uint32_t> technique_index( const QString& name ) const;
    QStringList technique_names() const;

    const std::vector<Measurement>& measurements( uint32_t sample_index ) const;
    const Measurement* measurement( uint32_t sample_index, const QString& technique ) const;
    const Measurement* reference_measurement( uint32_t sample_index ) const;

    // One database per technique, in technique order. The vector itself stays the same object
    // for the project's lifetime (the embedding creator keeps a pointer to it).
    std::vector<std::unique_ptr<Database>>& databases() noexcept;
    Database* database( uint32_t technique_index ) const;

    // Single-channel image of a sample's reference technique (sum over channels, missing values
    // skipped), in the sample's own pixel grid. Used as the target when aligning a technique.
    QSharedPointer<Dataset> sample_overview( uint32_t sample_index ) const;

    // ----- Changes ----- //

    // Matches a file's channels against a technique's project channels (or defines them, for
    // a technique the project does not have yet).
    channel_alignment::Alignment align_channels( const QString& technique, const Dataset& source ) const;

    // Adds a sample whose pixel grid is defined by `data.source`. Re-arranges the canvas.
    bool add_sample( const QString& name, NewMeasurement data );
    // Adds a technique to an existing sample.
    bool add_measurement( NewMeasurement data );
    bool remove_sample( uint32_t sample_index );
    bool rearrange( uint32_t columns );

    void rename_sample( uint32_t sample_index, const QString& name );
    void update_sample_color( uint32_t sample_index, vec4<float> color );
    void update_sample_visible( uint32_t sample_index, bool visible );

    void update_channel_options( const QString& technique, const channel_alignment::Options& options );

    uint32_t columns() const noexcept;

    // ----- Files ----- //

    // Saves into `directory` (which becomes the project's folder) or, if empty, into the
    // current folder. A saved project cannot move to another folder while it is open.
    bool save( const std::filesystem::path& directory = {} );
    static std::unique_ptr<Project> open( const std::filesystem::path& filepath, QString* error_message = nullptr );

    void mark_modified();

    // Accepted dialogs with their settings, oldest first: how the project's results were made
    // (plan Phase 5). Saved in the project file.
    const nlohmann::json& history() const noexcept;
    void record( const std::string& kind, const nlohmann::json& settings );

    // Transforms between the alignment dialog (pixel corners at whole numbers) and the project
    // file (pixel centres at whole numbers), see plan section 4.3
    static QTransform corner_to_centre( const QTransform& transform );
    static QTransform centre_to_corner( const QTransform& transform );

    static nlohmann::json transform_to_json( const QTransform& transform );
    static QTransform transform_from_json( const nlohmann::json& json );

signals:
    // Databases are about to be replaced; views referring to them must go now
    void databases_about_to_change() const;
    // Databases were replaced (samples or channels added or removed)
    void databases_changed() const;
    // Names, colours, visibility or the list of measurements changed
    void samples_changed() const;
    void modified_changed( bool modified ) const;

private:
    struct TechniquePlan
    {
        int32_t previous = -1;                   // index of the technique before the change, -1 if new
        Technique technique;                     // name, channels, options (dataset not set yet)
        std::vector<int32_t> previous_columns;   // per column: column before the change, -1 if new
    };

    struct Change
    {
        std::vector<SampleLayout::Sample> samples;  // ids kept for existing samples; positions arranged
        vec2<uint32_t> canvas {};
        std::vector<TechniquePlan> techniques;
        std::map<uint32_t, std::vector<Measurement>> measurements;  // by sample id
        std::vector<NewMeasurement> writes;
    };

    Change current_state() const;
    bool apply( Change change );
    void plan_measurement( Change& change, NewMeasurement& data ) const;

    QSharedPointer<TensorDataset<float>> make_dataset( const Technique& technique, Matrix<float> matrix, vec2<uint32_t> canvas ) const;
    void create_databases();
    void destroy_databases();

    std::filesystem::path store_path( const QString& filename ) const;
    QString next_store_filename( uint32_t technique_index );

    static void write_measurement( Matrix<float>& store, uint32_t canvas_width, const SampleLayout::Sample& sample, const Dataset& source, const Measurement& measurement );

    std::filesystem::path _directory;
    bool _modified = false;
    uint32_t _columns = 0;                      // 0 = automatic
    uint32_t _next_sample_id = 1;
    uint32_t _generation = 0;                   // makes store file names unique

    QSharedPointer<SampleLayout> _sample_layout;
    QSharedPointer<Segmentation> _segmentation;
    std::vector<Technique> _techniques;
    std::map<uint32_t, std::vector<Measurement>> _measurements;   // by sample id
    std::vector<std::unique_ptr<Database>> _databases;
    nlohmann::json _history = nlohmann::json::array();
};
