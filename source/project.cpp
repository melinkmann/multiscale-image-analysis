#include "project.hpp"

#include "data_store.hpp"
#include "database.hpp"
#include "segmentation.hpp"
#include "settings.hpp"

#include <qdatetime.h>
#include <qcolor.h>
#include <qfile.h>
#include <qsavefile.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <format>
#include <limits>
#include <numeric>
#include <set>

namespace
{
    constexpr auto project_format = "mia-project";
    constexpr auto project_version = 1;

    const std::array<const char*, 10> sample_colors {
        "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd",
        "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf"
    };

    vec4<float> color_from_name( const QString& name )
    {
        const auto color = QColor { name };
        return vec4<float> { static_cast<float>( color.redF() ), static_cast<float>( color.greenF() ), static_cast<float>( color.blueF() ), 1.0f };
    }

    QString to_qstring( const std::filesystem::path& path )
    {
        return QString::fromStdWString( path.wstring() );
    }
    std::filesystem::path to_path( const QString& text )
    {
        return std::filesystem::path { text.toStdWString() };
    }

    constexpr auto missing = std::numeric_limits<float>::quiet_NaN();
}

// ----- Construction ----- //

Project::Project() : QObject {}, _sample_layout { QSharedPointer<SampleLayout>::create() }
{
}

Project::~Project()
{
    this->destroy_databases();
}

// ----- Queries ----- //

const std::filesystem::path& Project::directory() const noexcept
{
    return _directory;
}
bool Project::is_saved() const noexcept
{
    return !_directory.empty();
}
bool Project::is_modified() const noexcept
{
    return _modified;
}
QString Project::display_name() const
{
    if( _directory.empty() )
    {
        return "Unsaved project";
    }
    return to_qstring( _directory.filename() );
}

QSharedPointer<SampleLayout> Project::sample_layout() const noexcept
{
    return _sample_layout;
}
QSharedPointer<Segmentation> Project::segmentation() const noexcept
{
    return _segmentation;
}

uint32_t Project::sample_count() const noexcept
{
    return _sample_layout->sample_count();
}
uint32_t Project::technique_count() const noexcept
{
    return static_cast<uint32_t>( _techniques.size() );
}
const Project::Technique& Project::technique( uint32_t technique_index ) const
{
    return _techniques.at( technique_index );
}
std::optional<uint32_t> Project::technique_index( const QString& name ) const
{
    for( uint32_t i = 0; i < _techniques.size(); ++i )
    {
        if( _techniques[i].name == name )
        {
            return i;
        }
    }
    return std::nullopt;
}
QStringList Project::technique_names() const
{
    auto names = QStringList {};
    for( const auto& technique : _techniques )
    {
        names.append( technique.name );
    }
    return names;
}

const std::vector<Project::Measurement>& Project::measurements( uint32_t sample_index ) const
{
    static const auto empty = std::vector<Measurement> {};
    if( sample_index >= this->sample_count() )
    {
        return empty;
    }
    const auto iterator = _measurements.find( _sample_layout->sample( sample_index ).id );
    return iterator == _measurements.end() ? empty : iterator->second;
}
const Project::Measurement* Project::measurement( uint32_t sample_index, const QString& technique ) const
{
    for( const auto& measurement : this->measurements( sample_index ) )
    {
        if( measurement.technique == technique )
        {
            return &measurement;
        }
    }
    return nullptr;
}
const Project::Measurement* Project::reference_measurement( uint32_t sample_index ) const
{
    for( const auto& measurement : this->measurements( sample_index ) )
    {
        if( measurement.reference )
        {
            return &measurement;
        }
    }
    return nullptr;
}

std::vector<std::unique_ptr<Database>>& Project::databases() noexcept
{
    return _databases;
}
Database* Project::database( uint32_t technique_index ) const
{
    return technique_index < _databases.size() ? _databases[technique_index].get() : nullptr;
}

QSharedPointer<Dataset> Project::sample_overview( uint32_t sample_index ) const
{
    const auto reference = this->reference_measurement( sample_index );
    if( !reference )
    {
        return nullptr;
    }
    const auto technique_index = this->technique_index( reference->technique );
    if( !technique_index )
    {
        return nullptr;
    }

    const auto& sample = _sample_layout->sample( sample_index );
    const auto& store = _techniques[*technique_index].dataset->intensities();
    const auto channel_count = store.dimensions()[1];
    const auto canvas_width = _sample_layout->canvas_width();

    auto values = Matrix<float> { { static_cast<size_t>( sample.width ) * sample.height, size_t { 1 } }, 0.0f };
    for( uint32_t y = 0; y < sample.height; ++y )
    {
        for( uint32_t x = 0; x < sample.width; ++x )
        {
            const auto* row = store.data() + ( static_cast<size_t>( sample.y + y ) * canvas_width + sample.x + x ) * channel_count;
            auto sum = 0.0;
            for( size_t channel = 0; channel < channel_count; ++channel )
            {
                if( !std::isnan( row[channel] ) )
                {
                    sum += row[channel];
                }
            }
            values.value( static_cast<size_t>( y ) * sample.width + x ) = static_cast<float>( sum );
        }
    }

    auto overview = QSharedPointer<TensorDataset<float>>::create( std::move( values ), Array<double> { 1, 0.0 } );
    overview->update_spatial_metadata( std::make_unique<Dataset::SpatialMetadata>( sample.width, sample.height ) );
    overview->update_channel_identifiers( Array<QString> { 1, QString { "Sum of %1" }.arg( reference->technique ) } );
    overview->update_identifier( sample.name );
    return overview;
}

// ----- Changes ----- //

channel_alignment::Alignment Project::align_channels( const QString& technique, const Dataset& source ) const
{
    // Channel positions are meaningful unless the importer only numbered named channels
    auto positions_are_indices = source.override_channel_identifiers().has_value();
    for( uint32_t channel = 0; channel < source.channel_count() && positions_are_indices; ++channel )
    {
        positions_are_indices = source.channel_position( channel ) == static_cast<double>( channel );
    }

    auto channels = std::vector<channel_alignment::SourceChannel> {};
    for( uint32_t channel = 0; channel < source.channel_count(); ++channel )
    {
        auto source_channel = channel_alignment::SourceChannel { source.channel_identifier( channel ), std::nullopt };
        if( !positions_are_indices )
        {
            source_channel.position = source.channel_position( channel );
        }
        channels.push_back( std::move( source_channel ) );
    }

    if( const auto index = this->technique_index( technique ) )
    {
        const auto& existing = _techniques[*index];
        return channel_alignment::align( existing.channels, channels, existing.options );
    }
    const auto options = channel_alignment::Options::from_json( Settings::value( "channel_alignment_options", nlohmann::json::object() ) );
    return channel_alignment::align( {}, channels, options );
}

Project::Change Project::current_state() const
{
    auto change = Change {};
    change.samples = _sample_layout->samples();
    change.canvas = vec2<uint32_t> { _sample_layout->canvas_width(), _sample_layout->canvas_height() };
    for( uint32_t i = 0; i < _techniques.size(); ++i )
    {
        auto plan = TechniquePlan {};
        plan.previous = static_cast<int32_t>( i );
        plan.technique.name = _techniques[i].name;
        plan.technique.channels = _techniques[i].channels;
        plan.technique.options = _techniques[i].options;
        plan.technique.store_filename = _techniques[i].store_filename;
        plan.previous_columns.resize( _techniques[i].channels.size() );
        std::iota( plan.previous_columns.begin(), plan.previous_columns.end(), 0 );
        change.techniques.push_back( std::move( plan ) );
    }
    change.measurements = _measurements;
    return change;
}

void Project::plan_measurement( Change& change, NewMeasurement& data ) const
{
    const auto& alignment = data.alignment;
    const auto& name = data.measurement.technique;

    auto plan = std::find_if( change.techniques.begin(), change.techniques.end(), [&name] ( const TechniquePlan& plan )
    {
        return plan.technique.name == name;
    } );
    if( plan == change.techniques.end() )
    {
        auto new_plan = TechniquePlan {};
        new_plan.previous = -1;
        new_plan.technique.name = name;
        new_plan.technique.options = alignment.options;
        new_plan.technique.channels = alignment.project_channels;
        new_plan.previous_columns.assign( alignment.project_channels.size(), -1 );
        change.techniques.push_back( std::move( new_plan ) );
    }
    else
    {
        // Compose: the alignment maps new columns to the plan's current columns, which the plan
        // maps to the columns of the store before the change
        auto previous_columns = std::vector<int32_t> {};
        for( const auto previous : alignment.previous_indices )
        {
            previous_columns.push_back( previous >= 0 ? plan->previous_columns[static_cast<size_t>( previous )] : -1 );
        }

        // Existing measurements of this technique keep pointing at the right source channels
        for( auto& [sample_id, measurements] : change.measurements )
        {
            for( auto& measurement : measurements )
            {
                if( measurement.technique != name )
                {
                    continue;
                }
                auto channel_map = std::vector<int32_t> {};
                for( const auto previous : alignment.previous_indices )
                {
                    const auto valid = previous >= 0 && static_cast<size_t>( previous ) < measurement.channel_map.size();
                    channel_map.push_back( valid ? measurement.channel_map[static_cast<size_t>( previous )] : -1 );
                }
                measurement.channel_map = std::move( channel_map );
            }
        }

        plan->technique.channels = alignment.project_channels;
        plan->technique.options = alignment.options;
        plan->previous_columns = std::move( previous_columns );
    }

    data.measurement.channel_map = alignment.source_indices;
    change.measurements[data.sample_id].push_back( data.measurement );
}

bool Project::add_sample( const QString& name, NewMeasurement data )
{
    const auto spatial_metadata = data.source ? data.source->spatial_metadata() : nullptr;
    if( !spatial_metadata || spatial_metadata->width == 0 || spatial_metadata->height == 0 )
    {
        Console::error( "Project::add_sample: the dataset has no image dimensions." );
        return false;
    }
    if( this->sample_count() >= 0xFFFE )
    {
        Console::error( "Project::add_sample: too many samples." );
        return false;
    }

    auto change = this->current_state();

    auto sample = SampleLayout::Sample {};
    sample.id = _next_sample_id;
    sample.name = name;
    sample.color = color_from_name( sample_colors[change.samples.size() % sample_colors.size()] );
    sample.width = spatial_metadata->width;
    sample.height = spatial_metadata->height;
    sample.particles = data.particles;
    change.samples.push_back( sample );
    change.canvas = SampleLayout::arrange( change.samples, _columns );

    data.sample_id = sample.id;
    data.measurement.reference = true;
    data.measurement.transform = QTransform {};
    data.measurement.source_width = sample.width;
    data.measurement.source_height = sample.height;
    this->plan_measurement( change, data );
    change.writes.push_back( std::move( data ) );

    if( !this->apply( std::move( change ) ) )
    {
        return false;
    }
    ++_next_sample_id;
    return true;
}

bool Project::add_measurement( NewMeasurement data )
{
    const auto sample_index = _sample_layout->sample_index_of_id( data.sample_id );
    if( !sample_index || !data.source || !data.source->spatial_metadata() )
    {
        Console::error( "Project::add_measurement: unknown sample or dataset without image dimensions." );
        return false;
    }
    if( this->measurement( *sample_index, data.measurement.technique ) )
    {
        Console::error( std::format( "Project::add_measurement: the sample already has a measurement of '{}'.", data.measurement.technique.toStdString() ) );
        return false;
    }

    auto change = this->current_state();
    data.measurement.reference = false;
    data.measurement.source_width = data.source->spatial_metadata()->width;
    data.measurement.source_height = data.source->spatial_metadata()->height;
    this->plan_measurement( change, data );
    change.writes.push_back( std::move( data ) );
    return this->apply( std::move( change ) );
}

bool Project::remove_sample( uint32_t sample_index )
{
    if( sample_index >= this->sample_count() || this->sample_count() <= 1 )
    {
        return false;
    }

    auto change = this->current_state();
    const auto id = change.samples[sample_index].id;
    change.samples.erase( change.samples.begin() + sample_index );
    change.measurements.erase( id );
    change.canvas = SampleLayout::arrange( change.samples, _columns );
    return this->apply( std::move( change ) );
}

bool Project::rearrange( uint32_t columns )
{
    const auto previous_columns = _columns;
    _columns = columns;

    auto change = this->current_state();
    change.canvas = SampleLayout::arrange( change.samples, _columns );
    if( !this->apply( std::move( change ) ) )
    {
        _columns = previous_columns;
        return false;
    }
    return true;
}

uint32_t Project::columns() const noexcept
{
    return _columns;
}

void Project::rename_sample( uint32_t sample_index, const QString& name )
{
    _sample_layout->update_name( sample_index, name );
    this->mark_modified();
    emit samples_changed();
}
void Project::update_sample_color( uint32_t sample_index, vec4<float> color )
{
    _sample_layout->update_color( sample_index, color );
    this->mark_modified();
    emit samples_changed();
}
void Project::update_sample_visible( uint32_t sample_index, bool visible )
{
    _sample_layout->update_visible( sample_index, visible );
    this->mark_modified();
    emit samples_changed();
}

void Project::update_channel_options( const QString& technique, const channel_alignment::Options& options )
{
    if( const auto index = this->technique_index( technique ) )
    {
        _techniques[*index].options = options;
        this->mark_modified();
    }
}

void Project::mark_modified()
{
    if( !_modified )
    {
        _modified = true;
        emit modified_changed( true );
    }
}

// ----- Applying changes ----- //

bool Project::apply( Change change )
{
    const auto old_canvas = vec2<uint32_t> { _sample_layout->canvas_width(), _sample_layout->canvas_height() };
    const auto& old_samples = _sample_layout->samples();

    // Old position of every sample that stays
    auto old_rectangles = std::map<uint32_t, SampleLayout::Sample> {};
    for( const auto& sample : old_samples )
    {
        old_rectangles[sample.id] = sample;
    }

    auto canvas_changed = change.canvas != old_canvas || change.samples.size() != old_samples.size();
    for( const auto& sample : change.samples )
    {
        const auto iterator = old_rectangles.find( sample.id );
        if( iterator == old_rectangles.end() || iterator->second.x != sample.x || iterator->second.y != sample.y )
        {
            canvas_changed = true;
        }
    }

    const auto canvas_width = change.canvas.x;
    const auto element_count = static_cast<size_t>( change.canvas.x ) * change.canvas.y;
    if( element_count == 0 || element_count > std::numeric_limits<uint32_t>::max() )
    {
        Console::error( std::format( "Project: invalid canvas size {} x {}.", change.canvas.x, change.canvas.y ) );
        return false;
    }

    // Which stores need rebuilding: a new canvas, a new technique or changed columns
    auto rebuild = std::vector<bool>( change.techniques.size(), false );
    for( size_t i = 0; i < change.techniques.size(); ++i )
    {
        const auto& plan = change.techniques[i];
        auto columns_changed = plan.previous < 0 || plan.previous_columns.size() != _techniques[static_cast<size_t>( plan.previous )].channels.size();
        for( size_t column = 0; column < plan.previous_columns.size() && !columns_changed; ++column )
        {
            columns_changed = plan.previous_columns[column] != static_cast<int32_t>( column );
        }
        rebuild[i] = canvas_changed || columns_changed;

        if( plan.technique.channels.empty() )
        {
            Console::error( std::format( "Project: technique '{}' has no channels.", plan.technique.name.toStdString() ) );
            return false;
        }
    }
    const auto structural = canvas_changed || std::find( rebuild.begin(), rebuild.end(), true ) != rebuild.end();

    // Build the new stores next to the old ones
    auto new_matrices = std::vector<std::optional<Matrix<float>>>( change.techniques.size() );
    auto new_filenames = std::vector<QString>( change.techniques.size() );
    auto created_files = std::vector<std::filesystem::path> {};
    try
    {
        for( size_t i = 0; i < change.techniques.size(); ++i )
        {
            if( !rebuild[i] )
            {
                continue;
            }
            const auto& plan = change.techniques[i];
            const auto column_count = plan.technique.channels.size();

            Console::info( std::format( "Project: building store for '{}' ({} pixels x {} channels)", plan.technique.name.toStdString(), element_count, column_count ) );
            if( this->is_saved() )
            {
                new_filenames[i] = this->next_store_filename( static_cast<uint32_t>( i ) );
                const auto path = this->store_path( new_filenames[i] );
                new_matrices[i] = data_store::create_matrix( path, element_count, column_count );
                created_files.push_back( path );
            }
            else
            {
                new_matrices[i] = data_store::allocate_matrix( element_count, column_count );
                if( !new_matrices[i]->data() )
                {
                    throw std::runtime_error( "Not enough memory. Save the project first, so that its data is kept on disk." );
                }
            }
            auto& matrix = *new_matrices[i];

            const Matrix<float>* old_matrix = nullptr;
            if( plan.previous >= 0 )
            {
                old_matrix = &_techniques[static_cast<size_t>( plan.previous )].dataset->intensities();
            }
            const auto old_column_count = old_matrix ? old_matrix->dimensions()[1] : size_t { 0 };

            auto identity_columns = old_matrix && old_column_count == column_count;
            for( size_t column = 0; column < column_count && identity_columns; ++column )
            {
                identity_columns = plan.previous_columns[column] == static_cast<int32_t>( column );
            }

            // Everything starts missing; then each sample that stays is copied over
            std::fill_n( matrix.data(), matrix.size(), missing );
            if( !old_matrix )
            {
                continue;
            }
            for( const auto& sample : change.samples )
            {
                const auto iterator = old_rectangles.find( sample.id );
                if( iterator == old_rectangles.end() )
                {
                    continue;
                }
                const auto& old = iterator->second;
                for( uint32_t y = 0; y < sample.height; ++y )
                {
                    const auto new_row = static_cast<size_t>( sample.y + y ) * canvas_width + sample.x;
                    const auto old_row = static_cast<size_t>( old.y + y ) * old_canvas.x + old.x;
                    auto* target = matrix.data() + new_row * column_count;
                    const auto* source = old_matrix->data() + old_row * old_column_count;

                    if( identity_columns )
                    {
                        std::copy_n( source, static_cast<size_t>( sample.width ) * column_count, target );
                        continue;
                    }
                    for( uint32_t x = 0; x < sample.width; ++x )
                    {
                        for( size_t column = 0; column < column_count; ++column )
                        {
                            const auto previous = plan.previous_columns[column];
                            target[column] = previous >= 0 ? source[static_cast<size_t>( previous )] : missing;
                        }
                        target += column_count;
                        source += old_column_count;
                    }
                }
            }
        }
    }
    catch( const std::exception& exception )
    {
        Console::error( std::format( "Project: building the data store failed: {}", exception.what() ) );
        new_matrices.clear();
        for( const auto& path : created_files )
        {
            auto ignored = std::error_code {};
            std::filesystem::remove( path, ignored );
        }
        return false;
    }

    // Write the new measurements
    auto written = std::vector<bool>( change.techniques.size(), false );
    for( const auto& data : change.writes )
    {
        const auto plan = std::find_if( change.techniques.begin(), change.techniques.end(), [&data] ( const TechniquePlan& plan )
        {
            return plan.technique.name == data.measurement.technique;
        } );
        const auto sample = std::find_if( change.samples.begin(), change.samples.end(), [&data] ( const SampleLayout::Sample& sample )
        {
            return sample.id == data.sample_id;
        } );
        if( plan == change.techniques.end() || sample == change.samples.end() )
        {
            continue;
        }

        const auto index = static_cast<size_t>( plan - change.techniques.begin() );
        auto& matrix = rebuild[index] ? *new_matrices[index] : _techniques[static_cast<size_t>( plan->previous )].dataset->mutable_intensities();
        Project::write_measurement( matrix, canvas_width, *sample, *data.source, data.measurement );
        written[index] = true;
    }

    if( !structural )
    {
        for( size_t i = 0; i < change.techniques.size(); ++i )
        {
            auto& technique = _techniques[static_cast<size_t>( change.techniques[i].previous )];
            technique.channels = change.techniques[i].technique.channels;
            technique.options = change.techniques[i].technique.options;
            if( written[i] )
            {
                emit technique.dataset->intensities_changed();
            }
        }
        _measurements = std::move( change.measurements );
        this->mark_modified();
        emit samples_changed();
        return true;
    }

    // New segmentation on the new canvas, keeping every sample's segments
    auto segmentation = _segmentation;
    if( canvas_changed || !segmentation )
    {
        segmentation = QSharedPointer<Segmentation>::create( static_cast<uint32_t>( element_count ) );
        if( _segmentation )
        {
            auto numbers = Array<uint32_t> { element_count, 0u };
            const auto& old_numbers = _segmentation->segment_numbers();
            for( const auto& sample : change.samples )
            {
                const auto iterator = old_rectangles.find( sample.id );
                if( iterator == old_rectangles.end() )
                {
                    continue;
                }
                const auto& old = iterator->second;
                for( uint32_t y = 0; y < sample.height; ++y )
                {
                    std::copy_n(
                        old_numbers.data() + static_cast<size_t>( old.y + y ) * old_canvas.x + old.x,
                        sample.width,
                        numbers.data() + static_cast<size_t>( sample.y + y ) * canvas_width + sample.x
                    );
                }
            }
            segmentation->assign( *_segmentation, std::move( numbers ) );
        }
    }

    // Replace databases, datasets and stores
    emit databases_about_to_change();
    this->destroy_databases();

    auto obsolete_files = std::vector<std::filesystem::path> {};
    auto techniques = std::vector<Technique> {};
    for( size_t i = 0; i < change.techniques.size(); ++i )
    {
        auto& plan = change.techniques[i];
        auto technique = plan.technique;
        if( rebuild[i] )
        {
            if( plan.previous >= 0 && !_techniques[static_cast<size_t>( plan.previous )].store_filename.isEmpty() )
            {
                obsolete_files.push_back( this->store_path( _techniques[static_cast<size_t>( plan.previous )].store_filename ) );
            }
            technique.store_filename = new_filenames[i];
            technique.dataset = this->make_dataset( technique, std::move( *new_matrices[i] ), change.canvas );    // the layout is updated below
        }
        else
        {
            technique.store_filename = _techniques[static_cast<size_t>( plan.previous )].store_filename;
            technique.dataset = _techniques[static_cast<size_t>( plan.previous )].dataset;
        }
        techniques.push_back( std::move( technique ) );
    }
    new_matrices.clear();

    // Releasing the old techniques releases their stores (no view refers to them any more)
    _techniques = std::move( techniques );
    _segmentation = segmentation;
    _measurements = std::move( change.measurements );
    _sample_layout->update_layout( change.canvas.x, change.canvas.y, std::move( change.samples ) );

    for( const auto& path : obsolete_files )
    {
        auto error = std::error_code {};
        if( !std::filesystem::remove( path, error ) && error )
        {
            Console::warning( std::format( "Project: could not delete the old store '{}': {}", path.string(), error.message() ) );
        }
    }

    this->create_databases();
    this->mark_modified();
    emit databases_changed();
    emit samples_changed();
    return true;
}

QSharedPointer<Dataset> Project::particle_block( const Dataset& particles, std::optional<vec2<uint32_t>> size )
{
    const auto count = particles.element_count();
    const auto channel_count = particles.channel_count();
    auto block = size.value_or( vec2<uint32_t> { 0, 0 } );
    if( !size )
    {
        block.x = std::max<uint32_t>( 1, static_cast<uint32_t>( std::ceil( std::sqrt( static_cast<double>( count ) ) ) ) );
        block.y = std::max<uint32_t>( 1, ( count + block.x - 1 ) / block.x );
    }
    const auto element_count = static_cast<uint64_t>( block.x ) * block.y;
    if( count == 0 || channel_count == 0 || element_count < count || element_count > std::numeric_limits<uint32_t>::max() )
    {
        return nullptr;
    }

    auto positions = Array<double> { channel_count, 0.0 };
    auto identifiers = Array<QString> { channel_count, QString {} };
    for( uint32_t channel_index = 0; channel_index < channel_count; ++channel_index )
    {
        positions[channel_index] = particles.channel_position( channel_index );
        identifiers[channel_index] = particles.channel_identifier( channel_index );
    }

    auto intensities = Matrix<float>::allocate( { static_cast<size_t>( element_count ), static_cast<size_t>( channel_count ) } );
    auto* target = intensities.data();
    std::fill_n( target, static_cast<size_t>( element_count ) * channel_count, std::numeric_limits<float>::quiet_NaN() );
    particles.visit( [&] ( const auto& typed )
    {
        const auto* source = typed.intensities().data();
        for( size_t i = 0; i < static_cast<size_t>( count ) * channel_count; ++i )
        {
            target[i] = static_cast<float>( source[i] );
        }
    } );

    auto dataset = QSharedPointer<TensorDataset<float>>::create( std::move( intensities ), std::move( positions ) );
    dataset->update_spatial_metadata( std::make_unique<Dataset::SpatialMetadata>( block.x, block.y ) );
    dataset->update_channel_identifiers( std::move( identifiers ) );
    dataset->update_identifier( particles.identifier() );
    Console::info( std::format( "Particle list: {} particles laid out as a {} x {} block", count, block.x, block.y ) );
    return dataset;
}

void Project::write_measurement( Matrix<float>& store, uint32_t canvas_width, const SampleLayout::Sample& sample, const Dataset& source, const Measurement& measurement )
{
    const auto column_count = store.dimensions()[1];
    const auto& channel_map = measurement.channel_map;
    const auto source_metadata = source.spatial_metadata();
    if( !source_metadata || channel_map.size() != column_count )
    {
        Console::error( "Project::write_measurement: dataset or channel map does not fit the store." );
        return;
    }
    const auto source_width = source_metadata->width;
    const auto source_height = source_metadata->height;

    auto invertible = false;
    const auto inverse = measurement.transform.inverted( &invertible );
    if( !invertible )
    {
        Console::error( "Project::write_measurement: the alignment transform is not invertible." );
        return;
    }
    const auto same_grid = measurement.transform.isIdentity() && source_width == sample.width && source_height == sample.height;

    source.visit( [&] ( const auto& typed )
    {
        const auto& intensities = typed.intensities();
        const auto source_channels = static_cast<size_t>( typed.channel_count() );
        const auto* values = intensities.data();

        const auto value_at = [&] ( size_t element, int32_t channel ) -> double
        {
            return static_cast<double>( values[element * source_channels + static_cast<size_t>( channel )] );
        };

        utility::iterate_parallel<uint32_t>( 0, sample.height, [&] ( uint32_t y )
        {
            auto* target = store.data() + ( static_cast<size_t>( sample.y + y ) * canvas_width + sample.x ) * column_count;
            for( uint32_t x = 0; x < sample.width; ++x, target += column_count )
            {
                if( same_grid )
                {
                    const auto element = static_cast<size_t>( y ) * source_width + x;
                    for( size_t column = 0; column < column_count; ++column )
                    {
                        target[column] = channel_map[column] >= 0 ? static_cast<float>( value_at( element, channel_map[column] ) ) : missing;
                    }
                    continue;
                }

                const auto position = inverse.map( QPointF { static_cast<qreal>( x ), static_cast<qreal>( y ) } );
                const auto sx = position.x();
                const auto sy = position.y();

                if( measurement.resampling == Resampling::eNearest )
                {
                    const auto ix = static_cast<int64_t>( std::floor( sx + 0.5 ) );
                    const auto iy = static_cast<int64_t>( std::floor( sy + 0.5 ) );
                    if( ix < 0 || iy < 0 || ix >= source_width || iy >= source_height )
                    {
                        std::fill_n( target, column_count, missing );
                        continue;
                    }
                    const auto element = static_cast<size_t>( iy ) * source_width + static_cast<size_t>( ix );
                    for( size_t column = 0; column < column_count; ++column )
                    {
                        target[column] = channel_map[column] >= 0 ? static_cast<float>( value_at( element, channel_map[column] ) ) : missing;
                    }
                }
                else
                {
                    if( !( sx >= 0.0 && sy >= 0.0 && sx <= source_width - 1.0 && sy <= source_height - 1.0 ) )
                    {
                        std::fill_n( target, column_count, missing );
                        continue;
                    }
                    const auto x0 = std::min<int64_t>( static_cast<int64_t>( std::floor( sx ) ), source_width - 1 );
                    const auto y0 = std::min<int64_t>( static_cast<int64_t>( std::floor( sy ) ), source_height - 1 );
                    const auto x1 = std::min<int64_t>( x0 + 1, source_width - 1 );
                    const auto y1 = std::min<int64_t>( y0 + 1, source_height - 1 );
                    const auto fx = sx - static_cast<double>( x0 );
                    const auto fy = sy - static_cast<double>( y0 );

                    const auto e00 = static_cast<size_t>( y0 ) * source_width + static_cast<size_t>( x0 );
                    const auto e01 = static_cast<size_t>( y0 ) * source_width + static_cast<size_t>( x1 );
                    const auto e10 = static_cast<size_t>( y1 ) * source_width + static_cast<size_t>( x0 );
                    const auto e11 = static_cast<size_t>( y1 ) * source_width + static_cast<size_t>( x1 );

                    for( size_t column = 0; column < column_count; ++column )
                    {
                        const auto channel = channel_map[column];
                        if( channel < 0 )
                        {
                            target[column] = missing;
                            continue;
                        }
                        const auto top = value_at( e00, channel ) * ( 1.0 - fx ) + value_at( e01, channel ) * fx;
                        const auto bottom = value_at( e10, channel ) * ( 1.0 - fx ) + value_at( e11, channel ) * fx;
                        target[column] = static_cast<float>( top * ( 1.0 - fy ) + bottom * fy );
                    }
                }
            }
        } );
    } );
}

QSharedPointer<TensorDataset<float>> Project::make_dataset( const Technique& technique, Matrix<float> matrix, vec2<uint32_t> canvas ) const
{
    const auto channel_count = technique.channels.size();

    // Positions must increase strictly (the dataset derives its label precision from the
    // smallest step), so channels without positions are numbered and equal positions nudged
    auto positions = Array<double> { channel_count, 0.0 };
    const auto all_positioned = std::all_of( technique.channels.begin(), technique.channels.end(), [] ( const channel_alignment::ProjectChannel& channel )
    {
        return channel.position.has_value();
    } );
    for( size_t i = 0; i < channel_count; ++i )
    {
        auto position = all_positioned ? *technique.channels[i].position : static_cast<double>( i );
        if( i > 0 && position <= positions[i - 1] )
        {
            position = positions[i - 1] + std::max( 1e-9, std::abs( positions[i - 1] ) * 1e-9 );
        }
        positions[i] = position;
    }

    auto identifiers = Array<QString> { channel_count, QString {} };
    for( size_t i = 0; i < channel_count; ++i )
    {
        identifiers[i] = technique.channels[i].name;
    }

    auto dataset = QSharedPointer<TensorDataset<float>>::create( std::move( matrix ), std::move( positions ) );
    dataset->update_spatial_metadata( std::make_unique<Dataset::SpatialMetadata>( canvas.x, canvas.y ) );
    dataset->update_channel_identifiers( std::move( identifiers ) );
    dataset->update_identifier( technique.name );
    return dataset;
}

void Project::create_databases()
{
    _databases.clear();

    // One grouping for all techniques: "group by sample" in one tab applies to every tab
    const auto grouping = QSharedPointer<ElementGrouping>::create( _segmentation, _sample_layout );
    for( const auto& technique : _techniques )
    {
        auto database = std::make_unique<Database>( technique.dataset, _segmentation );
        database->update_grouping( grouping );
        database->update_sample_layout( _sample_layout );
        _databases.push_back( std::move( database ) );
    }

    // Hovering a pixel in one technique highlights it in all of them
    for( auto& source : _databases )
    {
        for( auto& target : _databases )
        {
            if( source != target )
            {
                QObject::connect( source.get(), &Database::highlighted_element_index_changed, target.get(), &Database::update_highlighted_element_index );
            }
        }
    }

    QObject::connect( _segmentation.get(), &Segmentation::segment_numbers_changed, this, &Project::mark_modified, Qt::UniqueConnection );
    QObject::connect( _segmentation.get(), &Segmentation::segment_identifier_changed, this, &Project::mark_modified, Qt::UniqueConnection );
    QObject::connect( _segmentation.get(), &Segmentation::segment_color_changed, this, &Project::mark_modified, Qt::UniqueConnection );
    QObject::connect( _segmentation.get(), &Segmentation::segment_appended, this, &Project::mark_modified, Qt::UniqueConnection );
    QObject::connect( _segmentation.get(), &Segmentation::segment_removed, this, &Project::mark_modified, Qt::UniqueConnection );
}

void Project::destroy_databases()
{
    _databases.clear();
}

std::filesystem::path Project::store_path( const QString& filename ) const
{
    return _directory / to_path( filename );
}

QString Project::next_store_filename( uint32_t technique_index )
{
    ++_generation;
    return QString { "technique_%1_%2.npy" }.arg( technique_index ).arg( _generation );
}

// ----- Files ----- //

QTransform Project::corner_to_centre( const QTransform& transform )
{
    // centre coordinates = corner coordinates - 0.5 on both sides
    return QTransform::fromTranslate( 0.5, 0.5 ) * transform * QTransform::fromTranslate( -0.5, -0.5 );
}
QTransform Project::centre_to_corner( const QTransform& transform )
{
    return QTransform::fromTranslate( -0.5, -0.5 ) * transform * QTransform::fromTranslate( 0.5, 0.5 );
}

const nlohmann::json& Project::history() const noexcept
{
    return _history;
}
void Project::record( const std::string& kind, const nlohmann::json& settings )
{
    auto visible_samples = nlohmann::json::array();
    if( _sample_layout )
    {
        for( const auto& sample : _sample_layout->samples() )
        {
            if( sample.visible )
            {
                visible_samples.push_back( sample.name.toStdString() );
            }
        }
    }
    _history.push_back( nlohmann::json {
        { "time", QDateTime::currentDateTime().toString( Qt::ISODate ).toStdString() },
        { "kind", kind },
        { "visible_samples", visible_samples },
        { "settings", settings }
    } );
    this->mark_modified();
}

nlohmann::json Project::transform_to_json( const QTransform& transform )
{
    // Row-major 3 x 3 matrix acting on column vectors (x, y, 1), as in NumPy
    return nlohmann::json::array( {
        transform.m11(), transform.m21(), transform.m31(),
        transform.m12(), transform.m22(), transform.m32(),
        transform.m13(), transform.m23(), transform.m33()
    } );
}
QTransform Project::transform_from_json( const nlohmann::json& json )
{
    if( !json.is_array() || json.size() != 9 )
    {
        return QTransform {};
    }
    const auto m = [&json] ( size_t index ) { return json[index].get<double>(); };
    return QTransform {
        m( 0 ), m( 3 ), m( 6 ),
        m( 1 ), m( 4 ), m( 7 ),
        m( 2 ), m( 5 ), m( 8 )
    };
}

bool Project::save( const std::filesystem::path& directory )
{
    // If saving fails, the project keeps its previous folder (or stays unsaved)
    struct RestoreDirectory
    {
        std::filesystem::path& directory;
        const std::filesystem::path previous;
        bool keep = false;
        ~RestoreDirectory()
        {
            if( !keep )
            {
                directory = previous;
            }
        }
    } restore_directory { _directory, _directory };

    if( !directory.empty() )
    {
        auto ignored = std::error_code {};
        if( this->is_saved() && std::filesystem::weakly_canonical( directory, ignored ) != std::filesystem::weakly_canonical( _directory, ignored ) )
        {
            Console::error( "Project::save: a saved project cannot be moved to another folder while it is open." );
            return false;
        }
        auto error = std::error_code {};
        std::filesystem::create_directories( directory, error );
        if( error )
        {
            Console::error( std::format( "Project::save: cannot create '{}': {}", directory.string(), error.message() ) );
            return false;
        }
        _directory = directory;
    }
    if( _directory.empty() )
    {
        return false;
    }

    // Data stores
    for( uint32_t i = 0; i < _techniques.size(); ++i )
    {
        auto& technique = _techniques[i];
        const auto& matrix = technique.dataset->intensities();
        if( matrix.is_external() )
        {
            data_store::flush( matrix );
            continue;
        }
        if( technique.store_filename.isEmpty() )
        {
            technique.store_filename = this->next_store_filename( i );
        }
        if( !data_store::write_matrix( this->store_path( technique.store_filename ), matrix ) )
        {
            return false;
        }
    }

    // Segmentation
    {
        auto stream = MIAFileStream { _directory / segmentation_filename, std::ios::out };
        if( !stream )
        {
            Console::error( "Project::save: cannot write the segmentation." );
            return false;
        }
        _segmentation->serialize( stream );
    }

    // Project file
    auto json = nlohmann::json::object();
    json["format"] = project_format;
    json["version"] = project_version;
    json["application_version"] = config::application_version_string;
    json["canvas"] = { { "width", _sample_layout->canvas_width() }, { "height", _sample_layout->canvas_height() }, { "columns", _columns } };
    json["next_sample_id"] = _next_sample_id;
    json["generation"] = _generation;
    json["segmentation"] = segmentation_filename;
    json["history"] = _history;

    auto json_techniques = nlohmann::json::array();
    for( const auto& technique : _techniques )
    {
        auto json_channels = nlohmann::json::array();
        for( const auto& channel : technique.channels )
        {
            json_channels.push_back( channel.to_json() );
        }
        json_techniques.push_back( {
            { "name", technique.name.toStdString() },
            { "store", technique.store_filename.toStdString() },
            { "options", technique.options.to_json() },
            { "channels", json_channels }
        } );
    }
    json["techniques"] = json_techniques;

    auto json_samples = nlohmann::json::array();
    for( const auto& sample : _sample_layout->samples() )
    {
        auto json_measurements = nlohmann::json::array();
        if( const auto iterator = _measurements.find( sample.id ); iterator != _measurements.end() )
        {
            for( const auto& measurement : iterator->second )
            {
                json_measurements.push_back( {
                    { "technique", measurement.technique.toStdString() },
                    { "reference", measurement.reference },
                    { "source", measurement.source_path.toStdString() },
                    { "source_width", measurement.source_width },
                    { "source_height", measurement.source_height },
                    { "transform", Project::transform_to_json( measurement.transform ) },
                    { "resampling", measurement.resampling == Resampling::eNearest ? "nearest" : "bilinear" },
                    { "channel_map", measurement.channel_map }
                } );
            }
        }
        json_samples.push_back( {
            { "id", sample.id },
            { "name", sample.name.toStdString() },
            { "color", sample.color.qcolor().name().toStdString() },
            { "visible", sample.visible },
            { "particles", sample.particles },
            { "x", sample.x },
            { "y", sample.y },
            { "width", sample.width },
            { "height", sample.height },
            { "measurements", json_measurements }
        } );
    }
    json["samples"] = json_samples;

    auto file = QSaveFile { to_qstring( _directory / project_filename ) };
    if( !file.open( QFile::WriteOnly ) )
    {
        Console::error( "Project::save: cannot write the project file." );
        return false;
    }
    const auto text = json.dump( 2 );
    file.write( text.data(), static_cast<qint64>( text.size() ) );
    if( !file.commit() )
    {
        Console::error( "Project::save: writing the project file failed." );
        return false;
    }

    _modified = false;
    emit modified_changed( false );
    restore_directory.keep = true;
    return true;
}

std::unique_ptr<Project> Project::open( const std::filesystem::path& filepath, QString* error_message )
{
    const auto fail = [error_message] ( const QString& message ) -> std::unique_ptr<Project>
    {
        Console::error( "Project::open: " + message.toStdString() );
        if( error_message )
        {
            *error_message = message;
        }
        return nullptr;
    };

    auto file = QFile { to_qstring( filepath ) };
    if( !file.open( QFile::ReadOnly ) )
    {
        return fail( "Cannot open " + to_qstring( filepath ) );
    }
    const auto json = nlohmann::json::parse( file.readAll().toStdString(), nullptr, false );
    if( json.is_discarded() || !json.is_object() || json.value( "format", std::string {} ) != project_format )
    {
        return fail( "Not a MIA project file." );
    }
    if( json.value( "version", 0 ) > project_version )
    {
        return fail( "The project was saved by a newer version of MIA." );
    }

    try
    {
        auto project = std::make_unique<Project>();
        project->_directory = filepath.parent_path();

        const auto& canvas = json.at( "canvas" );
        const auto canvas_width = canvas.at( "width" ).get<uint32_t>();
        const auto canvas_height = canvas.at( "height" ).get<uint32_t>();
        project->_columns = canvas.value( "columns", 0u );
        project->_next_sample_id = json.value( "next_sample_id", 1u );
        if( json.contains( "history" ) && json["history"].is_array() )
        {
            project->_history = json["history"];
        }
        project->_generation = json.value( "generation", 0u );

        // Samples first: datasets take the canvas size from the layout
        auto samples = std::vector<SampleLayout::Sample> {};
        for( const auto& json_sample : json.at( "samples" ) )
        {
            auto sample = SampleLayout::Sample {};
            sample.id = json_sample.at( "id" ).get<uint32_t>();
            sample.name = QString::fromStdString( json_sample.value( "name", std::string { "Sample" } ) );
            sample.color = color_from_name( QString::fromStdString( json_sample.value( "color", std::string { "#1f77b4" } ) ) );
            sample.visible = json_sample.value( "visible", true );
            sample.particles = json_sample.value( "particles", 0u );
            sample.x = json_sample.at( "x" ).get<uint32_t>();
            sample.y = json_sample.at( "y" ).get<uint32_t>();
            sample.width = json_sample.at( "width" ).get<uint32_t>();
            sample.height = json_sample.at( "height" ).get<uint32_t>();
            if( sample.x + sample.width > canvas_width || sample.y + sample.height > canvas_height )
            {
                return fail( QString { "Sample '%1' lies outside the canvas." }.arg( sample.name ) );
            }

            auto measurements = std::vector<Measurement> {};
            for( const auto& json_measurement : json_sample.value( "measurements", nlohmann::json::array() ) )
            {
                auto measurement = Measurement {};
                measurement.technique = QString::fromStdString( json_measurement.at( "technique" ).get<std::string>() );
                measurement.reference = json_measurement.value( "reference", false );
                measurement.source_path = QString::fromStdString( json_measurement.value( "source", std::string {} ) );
                measurement.source_width = json_measurement.value( "source_width", 0u );
                measurement.source_height = json_measurement.value( "source_height", 0u );
                measurement.transform = Project::transform_from_json( json_measurement.value( "transform", nlohmann::json {} ) );
                measurement.resampling = json_measurement.value( "resampling", std::string { "bilinear" } ) == "nearest" ? Resampling::eNearest : Resampling::eBilinear;
                measurement.channel_map = json_measurement.value( "channel_map", std::vector<int32_t> {} );
                measurements.push_back( std::move( measurement ) );
            }
            project->_measurements[sample.id] = std::move( measurements );
            samples.push_back( std::move( sample ) );
        }
        project->_sample_layout->update_layout( canvas_width, canvas_height, std::move( samples ) );

        const auto element_count = static_cast<size_t>( canvas_width ) * canvas_height;
        for( const auto& json_technique : json.at( "techniques" ) )
        {
            auto technique = Technique {};
            technique.name = QString::fromStdString( json_technique.at( "name" ).get<std::string>() );
            technique.store_filename = QString::fromStdString( json_technique.at( "store" ).get<std::string>() );
            technique.options = channel_alignment::Options::from_json( json_technique.value( "options", nlohmann::json::object() ) );
            for( const auto& json_channel : json_technique.at( "channels" ) )
            {
                technique.channels.push_back( channel_alignment::ProjectChannel::from_json( json_channel ) );
            }

            auto error = std::string {};
            auto matrix = data_store::open_matrix( project->store_path( technique.store_filename ), true, &error );
            if( !matrix )
            {
                return fail( QString { "Cannot open the data of '%1': %2" }.arg( technique.name, QString::fromStdString( error ) ) );
            }
            if( matrix->dimensions()[0] != element_count || matrix->dimensions()[1] != technique.channels.size() || technique.channels.empty() )
            {
                return fail( QString { "The data of '%1' has %2 x %3 values, but the project expects %4 x %5." }
                    .arg( technique.name ).arg( matrix->dimensions()[0] ).arg( matrix->dimensions()[1] ).arg( element_count ).arg( technique.channels.size() ) );
            }
            technique.dataset = project->make_dataset( technique, std::move( *matrix ), vec2<uint32_t> { project->_sample_layout->canvas_width(), project->_sample_layout->canvas_height() } );
            project->_techniques.push_back( std::move( technique ) );
        }
        if( project->_techniques.empty() || project->sample_count() == 0 )
        {
            return fail( "The project has no samples." );
        }

        project->_segmentation = QSharedPointer<Segmentation>::create( static_cast<uint32_t>( element_count ) );
        const auto segmentation_path = project->_directory / json.value( "segmentation", std::string { segmentation_filename } );
        if( std::filesystem::exists( segmentation_path ) )
        {
            auto stream = MIAFileStream { segmentation_path, std::ios::in };
            if( !stream || !project->_segmentation->deserialize( stream ) )
            {
                Console::warning( "Project::open: the segmentation could not be read; starting without segments." );
            }
        }

        project->create_databases();
        project->_modified = false;
        return project;
    }
    catch( const std::exception& exception )
    {
        return fail( QString { "The project file is damaged: %1" }.arg( exception.what() ) );
    }
}
