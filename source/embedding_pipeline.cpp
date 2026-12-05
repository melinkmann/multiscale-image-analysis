#include "embedding_pipeline.hpp"

#include "database.hpp"
#include "feature.hpp"
#include "sample_layout.hpp"

#include <qfile.h>
#include <qstringlist.h>

namespace embedding_pipeline
{
    namespace
    {
        constexpr auto module_name = "mia_embedding";
        constexpr auto module_resource = ":/python/mia_embedding.py";

        py::memoryview feature_memoryview( const Feature& feature )
        {
            const auto& values = feature.values();
            return py::memoryview::from_buffer( values.data(), { values.size() }, { sizeof( double ) } );
        }
    }

    py::object module()
    {
        auto modules = py::object { py::module_::import( "sys" ).attr( "modules" ) };
        if( modules.contains( module_name ) )
        {
            return modules[module_name];
        }

        auto file = QFile { module_resource };
        if( !file.open( QIODevice::ReadOnly ) )
        {
            throw std::runtime_error { "The embedding module is missing from the application's resources" };
        }
        const auto source = file.readAll().toStdString();

        auto module = py::object { py::module_::import( "types" ).attr( "ModuleType" )( module_name ) };
        auto globals = py::object { module.attr( "__dict__" ) };
        globals["__file__"] = module_resource;
        py::exec( py::str { source }, globals );
        modules[module_name] = module;
        return module;
    }

    std::optional<py::list> inputs( const std::vector<Block>& blocks, QString& error )
    {
        auto result = py::list {};
        for( const auto& block : blocks )
        {
            const auto dataset = block.database->dataset();
            const auto technique = dataset->identifier().toStdString();

            auto column_names = py::list {};
            auto block_dict = py::dict {};
            block_dict["name"] = technique;
            block_dict["weight"] = block.weight;

            if( block.features )
            {
                auto arrays = py::list {};
                for( const auto& feature : block.feature_list )
                {
                    arrays.append( feature_memoryview( *feature ) );
                    column_names.append( feature->identifier().toStdString() );
                }
                block_dict["kind"] = "features";
                block_dict["data"] = arrays;
                block_dict["columns"] = py::list {};
            }
            else
            {
                auto dataset_memoryview = std::optional<py::memoryview> {};
                dataset->visit( [&dataset_memoryview] ( const auto& dataset )
                {
                    using value_type = std::remove_cvref_t<decltype( dataset )>::value_type;
                    dataset_memoryview = py::memoryview::from_buffer(
                        dataset.intensities().data(),
                        { static_cast<size_t>( dataset.element_count() ), static_cast<size_t>( dataset.channel_count() ) },
                        { static_cast<size_t>( dataset.channel_count() ) * sizeof( value_type ), sizeof( value_type ) }
                    );
                } );
                if( !dataset_memoryview )
                {
                    error = "The values of " + dataset->identifier() + " cannot be used for an embedding.";
                    return std::nullopt;
                }

                auto columns = py::list {};
                for( const auto channel_index : block.channels )
                {
                    columns.append( channel_index );
                    column_names.append( dataset->channel_identifier( channel_index ).toStdString() );
                }
                block_dict["kind"] = "channels";
                block_dict["data"] = *dataset_memoryview;
                block_dict["columns"] = columns;
            }

            block_dict["column_names"] = column_names;
            result.append( block_dict );
        }
        return result;
    }

    std::optional<std::vector<Block>> resolve( py::handle model, const std::vector<std::unique_ptr<Database>>& databases, QString& error )
    {
        auto blocks = std::vector<Block> {};
        auto problems = QStringList {};

        for( const auto entry : model["blocks"] )
        {
            const auto technique = QString::fromStdString( entry["name"].cast<std::string>() );
            const auto kind = entry["kind"].cast<std::string>();
            const auto names = entry["column_names"].cast<std::vector<std::string>>();

            const auto iterator = std::find_if( databases.begin(), databases.end(), [&technique] ( const std::unique_ptr<Database>& database )
            {
                return database->dataset()->identifier() == technique;
            } );
            if( iterator == databases.end() )
            {
                problems.append( "The technique " + technique + " is not open." );
                continue;
            }

            auto block = Block {};
            block.database = iterator->get();
            block.features = kind == "features";
            block.weight = entry["weight"].cast<double>();

            auto missing = QStringList {};
            if( block.features )
            {
                const auto features = block.database->features();
                for( const auto& name : names )
                {
                    const auto identifier = QString::fromStdString( name );
                    auto found = QSharedPointer<const Feature> {};
                    for( qsizetype feature_index = 0; feature_index < features->object_count(); ++feature_index )
                    {
                        if( features->object( feature_index )->identifier() == identifier )
                        {
                            found = features->object( feature_index );
                            break;
                        }
                    }
                    if( found )
                    {
                        block.feature_list.push_back( found );
                    }
                    else
                    {
                        missing.append( identifier );
                    }
                }
            }
            else
            {
                const auto dataset = block.database->dataset();
                const auto stored = entry["columns"].cast<std::vector<int64_t>>();
                for( size_t i = 0; i < names.size(); ++i )
                {
                    const auto identifier = QString::fromStdString( names[i] );

                    // The stored index first, any channel of that name otherwise
                    auto channel = std::optional<uint32_t> {};
                    if( i < stored.size() && stored[i] >= 0 && stored[i] < dataset->channel_count() && dataset->channel_identifier( static_cast<uint32_t>( stored[i] ) ) == identifier )
                    {
                        channel = static_cast<uint32_t>( stored[i] );
                    }
                    for( uint32_t channel_index = 0; !channel && channel_index < dataset->channel_count(); ++channel_index )
                    {
                        if( dataset->channel_identifier( channel_index ) == identifier )
                        {
                            channel = channel_index;
                        }
                    }

                    if( channel )
                    {
                        block.channels.push_back( *channel );
                    }
                    else
                    {
                        missing.append( identifier );
                    }
                }
            }

            if( !missing.isEmpty() )
            {
                const auto shown = missing.size() > 8 ? missing.mid( 0, 8 ).join( ", " ) + QString { " and %1 more" }.arg( missing.size() - 8 ) : missing.join( ", " );
                problems.append( technique + ( block.features ? " lacks the features " : " lacks the channels " ) + shown + "." );
            }
            blocks.push_back( std::move( block ) );
        }

        if( !problems.isEmpty() )
        {
            error = "The embedding was made from data that is not available:\n" + problems.join( "\n" );
            return std::nullopt;
        }
        return blocks;
    }

    py::dict sample_arguments( const SampleLayout* sample_layout, uint32_t element_count )
    {
        auto arguments = py::dict {};
        if( !sample_layout || sample_layout->element_count() != element_count || sample_layout->sample_count() == 0 )
        {
            return arguments;
        }

        const auto& element_samples = sample_layout->element_samples();
        arguments["element_samples"] = py::memoryview::from_buffer( element_samples.data(), { element_samples.size() }, { sizeof( uint16_t ) } );

        auto ids = py::list {};
        auto names = py::list {};
        for( const auto& sample : sample_layout->samples() )
        {
            ids.append( sample.id );
            names.append( sample.name.toStdString() );
        }
        arguments["sample_ids"] = ids;
        arguments["sample_names"] = names;
        return arguments;
    }

    QString error_message( const py::error_already_set& error )
    {
        try
        {
            return QString::fromStdString( py::str { error.value() }.cast<std::string>() );
        }
        catch( ... )
        {
            return QString::fromStdString( error.what() );
        }
    }

    bool is_pipeline( py::handle model )
    {
        return !model.is_none() && module().attr( "is_pipeline" )( model ).cast<bool>();
    }
    bool can_project( py::handle model )
    {
        return !model.is_none() && module().attr( "can_project" )( model ).cast<bool>();
    }
    QString describe( py::handle model )
    {
        return QString::fromStdString( module().attr( "describe" )( model ).cast<std::string>() );
    }
}
