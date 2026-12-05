#pragma once
#include <filesystem>
#include <qsharedpointer.h>

class Dataset;

class DatasetImporter
{
public:
    static QSharedPointer<Dataset> from_csv( const std::filesystem::path& filepath );
    static QSharedPointer<Dataset> from_data_dims_freq( const std::filesystem::path& filepath );
    static QSharedPointer<Dataset> from_hdf5( const std::filesystem::path& filepath );
    static QSharedPointer<Dataset> from_matrix( const std::filesystem::path& filepath );
    static QSharedPointer<Dataset> from_mia( const std::filesystem::path& filepath );
    static QSharedPointer<Dataset> from_la_icp_ms( const std::filesystem::path& filepath );
    static QSharedPointer<Dataset> from_laser_info( const std::filesystem::path& filepath );
    static QSharedPointer<Dataset> from_laser_lines( const std::filesystem::path& filepath );
    static QSharedPointer<Dataset> from_rpl( const std::filesystem::path& filepath );
    static QSharedPointer<Dataset> from_single_particle_composition( const std::filesystem::path& filepath );
    static QSharedPointer<Dataset> from_single_particle_csv( const std::filesystem::path& filepath );
    static QSharedPointer<Dataset> from_table( const std::filesystem::path& filepath );
    static QSharedPointer<Dataset> from_xyz( const std::filesystem::path& filepath );
    static QSharedPointer<Dataset> from_zarr( const std::filesystem::path& filepath );

    // Imports a file, choosing the importer by file name and extension.
    static QSharedPointer<Dataset> from_file( const std::filesystem::path& filepath );

    // Asks for a file and imports it. `selected_filepath` receives the chosen path.
    static QSharedPointer<Dataset> execute_dialog( std::filesystem::path* selected_filepath = nullptr );

private:
    DatasetImporter() = delete;
};