#include "embedding.hpp"

#include "filestream.hpp"

#include <fstream>
#include <sstream>

// ----- Embedding ----- //

Embedding::Embedding( std::vector<uint32_t> indices, std::vector<vec2<float>> coordinates, std::vector<uint8_t> layers )
    : _indices { std::move( indices ) }, _coordinates { std::move( coordinates ) }, _layers { std::move( layers ) }, _model { py::none {} }
{
    const auto count = std::min( _indices.size(), _coordinates.size() );
    _indices.resize( count );
    _coordinates.resize( count );
    _layers.resize( count, Layer::eTraining );

    // Sorted by element index (files written by other programs may not be)
    if( !std::is_sorted( _indices.begin(), _indices.end() ) )
    {
        auto order = std::vector<size_t>( count );
        std::iota( order.begin(), order.end(), size_t { 0 } );
        std::stable_sort( order.begin(), order.end(), [this] ( size_t a, size_t b ) { return _indices[a] < _indices[b]; } );

        auto indices = std::vector<uint32_t>( count );
        auto coordinates = std::vector<vec2<float>>( count );
        auto sorted_layers = std::vector<uint8_t>( count );
        for( size_t i = 0; i < count; ++i )
        {
            indices[i] = _indices[order[i]];
            coordinates[i] = _coordinates[order[i]];
            sorted_layers[i] = _layers[order[i]];
        }
        _indices = std::move( indices );
        _coordinates = std::move( coordinates );
        _layers = std::move( sorted_layers );
    }

    _search_tree.reset( new SearchTree { _coordinates } );
}

const std::vector<uint32_t>& Embedding::indices() const noexcept
{
    return _indices;
}
const std::vector<vec2<float>>& Embedding::coordinates() const noexcept
{
    return _coordinates;
}
const std::vector<uint8_t>& Embedding::layers() const noexcept
{
    return _layers;
}
bool Embedding::has_projection() const noexcept
{
    return std::any_of( _layers.begin(), _layers.end(), [] ( uint8_t layer ) { return layer == Layer::eProjected; } );
}
std::optional<uint32_t> Embedding::point_index( uint32_t element_index ) const
{
    const auto iterator = std::lower_bound( _indices.begin(), _indices.end(), element_index );
    if( iterator != _indices.end() && *iterator == element_index )
    {
        return static_cast<uint32_t>( std::distance( _indices.begin(), iterator ) );
    }
    return std::nullopt;
}

const QString& Embedding::description() const noexcept
{
    return _description;
}
void Embedding::update_description( const QString& description )
{
    _description = description;
}

std::optional<QString> Embedding::save( const std::filesystem::path& filepath, bool include_model ) const
{
    const auto extension = filepath.extension();
    if( extension == ".csv" )
    {
        auto stream = std::ofstream { filepath };
        if( !stream )
        {
            return QString { "The file could not be opened for writing." };
        }
        const auto projection = this->has_projection();
        for( size_t i = 0; i < _indices.size(); ++i )
        {
            stream << _indices[i] << ',' << _coordinates[i].x << ',' << _coordinates[i].y;
            if( projection )
            {
                stream << ',' << static_cast<uint32_t>( _layers[i] );
            }
            stream << '\n';
        }
        return stream ? std::nullopt : std::optional<QString> { "Writing the file failed." };
    }
    if( extension == ".mia" )
    {
        auto stream = MIAFileStream { filepath, std::ios::out };
        if( !stream )
        {
            return QString { "The file could not be opened for writing." };
        }

        // Format "Embedding2", version 1: description, points, layers, model (optional)
        stream.write( std::string { "Embedding2" } );
        stream.write( uint32_t { 1 } );
        stream.write( _description.toStdString() );
        stream.write( static_cast<uint32_t>( _indices.size() ) );
        stream.write( _indices.data(), _indices.size() * sizeof( uint32_t ) );
        stream.write( _coordinates.data(), _coordinates.size() * sizeof( vec2<float> ) );
        stream.write( _layers.data(), _layers.size() * sizeof( uint8_t ) );

        const auto with_model = include_model && !_model.is_none();
        stream.write( static_cast<uint8_t>( with_model ? 1 : 0 ) );
        if( with_model )
        {
            try
            {
                stream.write( _model );
            }
            catch( const py::error_already_set& error )
            {
                return QString { "The model could not be saved: " } + QString::fromStdString( error.what() );
            }
        }
        return stream ? std::nullopt : std::optional<QString> { "Writing the file failed." };
    }
    return QString { "Unsupported file format (use .mia or .csv)." };
}

QSharedPointer<Embedding> Embedding::load( const std::filesystem::path& filepath, QString& error )
{
    auto indices = std::vector<uint32_t> {};
    auto coordinates = std::vector<vec2<float>> {};
    auto layers = std::vector<uint8_t> {};
    auto description = QString {};
    auto model = py::object { py::none {} };

    const auto extension = filepath.extension();
    if( extension == ".csv" )
    {
        auto stream = std::ifstream { filepath };
        if( !stream )
        {
            error = "The file could not be opened.";
            return nullptr;
        }

        // index,x,y[,layer]; lines that do not start like that (a header) are skipped
        auto line = std::string {};
        while( std::getline( stream, line ) )
        {
            auto linestream = std::istringstream { line };
            auto index = uint32_t { 0 };
            auto x = 0.0f;
            auto y = 0.0f;
            auto separator = char {};
            if( !( linestream >> index >> separator >> x >> separator >> y ) )
            {
                continue;
            }
            auto layer = uint32_t { 0 };
            if( !( linestream >> separator >> layer ) )
            {
                layer = 0;
            }
            indices.push_back( index );
            coordinates.push_back( vec2<float> { x, y } );
            layers.push_back( layer == 1 ? Layer::eProjected : Layer::eTraining );
        }
    }
    else if( extension == ".mia" )
    {
        auto stream = MIAFileStream { filepath, std::ios::in };
        if( !stream )
        {
            error = "The file could not be opened, or it is not a MIA file.";
            return nullptr;
        }

        auto file_error = std::error_code {};
        const auto file_size = std::filesystem::file_size( filepath, file_error );
        const auto plausible = [&] ( uint64_t count )
        {
            return !file_error && count * ( sizeof( uint32_t ) + sizeof( vec2<float> ) ) <= file_size;
        };

        const auto identifier = stream.read<std::string>();
        auto with_model = false;
        if( identifier == "Embedding" )
        {
            const auto count = stream.read<uint32_t>();
            if( !plausible( count ) )
            {
                error = "The file is damaged.";
                return nullptr;
            }
            indices.resize( count );
            coordinates.resize( count );
            stream.read( indices.data(), count * sizeof( uint32_t ) );
            stream.read( coordinates.data(), count * sizeof( vec2<float> ) );
            with_model = stream.application_version() >= config::ApplicationVersion { 1, 0, 4 } && !stream.finished();
        }
        else if( identifier == "Embedding2" )
        {
            const auto version = stream.read<uint32_t>();
            if( version > 1 )
            {
                error = "The embedding was saved by a newer version of MIA.";
                return nullptr;
            }
            description = QString::fromStdString( stream.read<std::string>() );
            const auto count = stream.read<uint32_t>();
            if( !plausible( count ) )
            {
                error = "The file is damaged.";
                return nullptr;
            }
            indices.resize( count );
            coordinates.resize( count );
            layers.resize( count );
            stream.read( indices.data(), count * sizeof( uint32_t ) );
            stream.read( coordinates.data(), count * sizeof( vec2<float> ) );
            stream.read( layers.data(), count * sizeof( uint8_t ) );
            with_model = stream.read<uint8_t>() != 0;
        }
        else
        {
            error = "The file does not contain an embedding.";
            return nullptr;
        }

        if( !stream )
        {
            error = "The file is incomplete.";
            return nullptr;
        }

        if( with_model )
        {
            Console::info( "Importing embedding model..." );
            try
            {
                stream.read( model );
            }
            catch( const py::error_already_set& python_error )
            {
                Console::warning( std::format( "The embedding's model could not be loaded: {}", python_error.what() ) );
                model = py::none {};
            }
        }
    }
    else
    {
        error = "Unsupported file format (use .mia or .csv).";
        return nullptr;
    }

    if( indices.empty() )
    {
        error = "The file contains no points.";
        return nullptr;
    }

    auto embedding = QSharedPointer<Embedding>::create( std::move( indices ), std::move( coordinates ), std::move( layers ) );
    embedding->update_description( description );
    embedding->update_model( model );
    return embedding;
}

void Embedding::update_model( py::object model ) noexcept
{
    _model = model;
    emit this->model_changed( _model );
}
py::object Embedding::model() const noexcept
{
    return _model;
}

const Embedding::SearchTree& Embedding::search_tree() const noexcept
{
    return *_search_tree;
}

// ----- Embedding::SearchTree ----- //

Embedding::SearchTree::SearchTree( const std::vector<vec2<float>>& points ) : _points { points }, _indices( _points.size() )
{
    std::iota( _indices.begin(), _indices.end(), 0 );
    this->construct_partitions_recursive( Partition::Axis::eX, 0, static_cast<uint32_t>( _points.size() ) );
}

const std::vector<vec2<float>>& Embedding::SearchTree::points() const noexcept
{
    return _points;
}
uint32_t Embedding::SearchTree::nearest_neighbor( vec2<float> point ) const
{
    auto current = uint32_t { 0 };
    while( true )
    {
        const auto& partition = _partitions[current];

        if( partition.axis == Partition::Axis::eNone )
        {
            struct
            {
                uint32_t index {};
                double distance {};
            } nearest { std::numeric_limits<uint32_t>::max(), std::numeric_limits<double>::max() };

            for( uint32_t i { partition.begin }; i < partition.end; ++i )
            {
                const double distance { ( _points[_indices[i]] - point ).length() };
                if( distance < nearest.distance ) nearest = { _indices[i], distance };
            }

            return nearest.index;
        }

        if( partition.axis == Partition::Axis::eX ) current = point.x < partition.value ? partition.lower : partition.upper;
        else current = point.y < partition.value ? partition.lower : partition.upper;
    }
}

uint32_t Embedding::SearchTree::construct_partitions_recursive( Partition::Axis axis, uint32_t begin, uint32_t end )
{
    if( end - begin <= 16 )
    {
        const auto index = static_cast<uint32_t>( _partitions.size() );
        const auto partition = Partition {
            begin, end, Partition::Axis::eNone, 0.0, std::numeric_limits<uint32_t>::max(), std::numeric_limits<uint32_t>::max()
        };
        _partitions.push_back( partition );
        return index;
    }

    const auto comparison {
        axis == Partition::Axis::eX ?
        std::function<bool( uint32_t, uint32_t )> { [this]( uint32_t a, uint32_t b ) { return _points[a].x < _points[b].x; } } :
        std::function<bool( uint32_t, uint32_t )> { [this]( uint32_t a, uint32_t b ) { return _points[a].y < _points[b].y; } }
    };
    auto middle = ( begin + end ) / 2;
    std::nth_element( _indices.begin() + begin, _indices.begin() + middle, _indices.begin() + end, comparison );

    const auto point_value = [this, axis] ( uint32_t pointIndex )
    {
        return axis == Partition::Axis::eX ? _points[pointIndex].x : _points[pointIndex].y;
    };
    const auto value = point_value( _indices[middle] );
    for( ; middle < end - 1 && point_value( _indices[middle++ + 1] ) == value; );

    const auto partition = Partition {
        begin, end, axis, value, std::numeric_limits<uint32_t>::max(), std::numeric_limits<uint32_t>::max()
    };
    const auto index = static_cast<uint32_t>( _partitions.size() );
    _partitions.push_back( partition );

    const auto next_axis = Partition::Axis { axis == Partition::Axis::eX ? Partition::Axis::eY : Partition::Axis::eX };
    _partitions[index].lower = this->construct_partitions_recursive( next_axis, begin, middle );
    _partitions[index].upper = this->construct_partitions_recursive( next_axis, middle, end );

    return index;
}