#define NOMINMAX
#include <Windows.h>

#include "data_store.hpp"

#include "console.hpp"

#include <algorithm>
#include <cstring>
#include <format>
#include <fstream>
#include <stdexcept>

namespace data_store
{
    namespace
    {
        constexpr char magic[] = "\x93NUMPY";
        constexpr size_t magic_size = 6;

        // Owns a file handle, its mapping and the mapped view. Matrices refer to it through
        // Tensor's external owner, so it is released with the last matrix.
        struct MappedFile
        {
            HANDLE file = INVALID_HANDLE_VALUE;
            HANDLE mapping = nullptr;
            void* view = nullptr;
            size_t size = 0;

            MappedFile() = default;
            MappedFile( const MappedFile& ) = delete;
            MappedFile& operator=( const MappedFile& ) = delete;

            ~MappedFile()
            {
                if( view )
                {
                    FlushViewOfFile( view, 0 );
                    UnmapViewOfFile( view );
                }
                if( mapping )
                {
                    CloseHandle( mapping );
                }
                if( file != INVALID_HANDLE_VALUE )
                {
                    CloseHandle( file );
                }
            }
        };

        std::string last_error_message( const std::string& action )
        {
            return std::format( "{} failed (Windows error {})", action, GetLastError() );
        }

        // Errors are passed up as text; the public functions log them once.
        void set_error( std::string* error, const std::string& message )
        {
            if( error )
            {
                *error = message;
            }
        }

        // Parses the dictionary text of a .npy header, for example
        // {'descr': '<f4', 'fortran_order': False, 'shape': (100, 20), }
        std::optional<NpyHeader> parse_dictionary( const std::string& text, size_t data_offset, std::string* error )
        {
            auto header = NpyHeader {};
            header.data_offset = data_offset;

            const auto find_value = [&text] ( const char* key ) -> size_t
            {
                const auto single = text.find( std::format( "'{}'", key ) );
                const auto position = ( single != std::string::npos ) ? single : text.find( std::format( "\"{}\"", key ) );
                if( position == std::string::npos )
                {
                    return std::string::npos;
                }
                const auto colon = text.find( ':', position );
                if( colon == std::string::npos )
                {
                    return std::string::npos;
                }
                return text.find_first_not_of( " \t", colon + 1 );
            };

            const auto descr_position = find_value( "descr" );
            if( descr_position == std::string::npos || ( text[descr_position] != '\'' && text[descr_position] != '"' ) )
            {
                set_error( error, "The .npy header has no 'descr' entry." );
                return std::nullopt;
            }
            const auto quote = text[descr_position];
            const auto descr_end = text.find( quote, descr_position + 1 );
            if( descr_end == std::string::npos )
            {
                set_error( error, "The .npy header is malformed." );
                return std::nullopt;
            }
            header.descr = text.substr( descr_position + 1, descr_end - descr_position - 1 );

            const auto order_position = find_value( "fortran_order" );
            if( order_position == std::string::npos )
            {
                set_error( error, "The .npy header has no 'fortran_order' entry." );
                return std::nullopt;
            }
            header.fortran_order = text.compare( order_position, 4, "True" ) == 0;

            const auto shape_position = find_value( "shape" );
            if( shape_position == std::string::npos || text[shape_position] != '(' )
            {
                set_error( error, "The .npy header has no 'shape' entry." );
                return std::nullopt;
            }
            const auto shape_end = text.find( ')', shape_position );
            if( shape_end == std::string::npos )
            {
                set_error( error, "The .npy header is malformed." );
                return std::nullopt;
            }

            auto number = std::string {};
            for( auto position = shape_position + 1; position <= shape_end; ++position )
            {
                const auto character = text[position];
                if( character >= '0' && character <= '9' )
                {
                    number.push_back( character );
                }
                else if( !number.empty() )
                {
                    header.shape.push_back( static_cast<size_t>( std::stoull( number ) ) );
                    number.clear();
                }
            }
            return header;
        }

        std::optional<NpyHeader> parse_header_bytes( const char* bytes, size_t available, std::string* error, size_t* required = nullptr )
        {
            if( available < 10 || std::memcmp( bytes, magic, magic_size ) != 0 )
            {
                set_error( error, "Not a .npy file." );
                return std::nullopt;
            }

            const auto major = static_cast<uint8_t>( bytes[6] );
            auto header_length = size_t { 0 };
            auto prefix = size_t { 0 };
            if( major == 1 )
            {
                header_length = static_cast<uint8_t>( bytes[8] ) | ( static_cast<size_t>( static_cast<uint8_t>( bytes[9] ) ) << 8 );
                prefix = 10;
            }
            else if( major == 2 || major == 3 )
            {
                if( available < 12 )
                {
                    set_error( error, "The .npy header is truncated." );
                    return std::nullopt;
                }
                header_length = 0;
                for( int i = 3; i >= 0; --i )
                {
                    header_length = ( header_length << 8 ) | static_cast<uint8_t>( bytes[8 + i] );
                }
                prefix = 12;
            }
            else
            {
                set_error( error, std::format( "Unsupported .npy format version {}.", major ) );
                return std::nullopt;
            }

            if( required )
            {
                *required = prefix + header_length;
            }
            if( available < prefix + header_length )
            {
                set_error( error, "The .npy header is truncated." );
                return std::nullopt;
            }
            return parse_dictionary( std::string { bytes + prefix, header_length }, prefix + header_length, error );
        }

        bool is_float32_matrix( const NpyHeader& header, std::string* error )
        {
            if( header.descr != "<f4" && header.descr != "=f4" && header.descr != "|f4" )
            {
                set_error( error, std::format( "Expected float32 values ('<f4'), found '{}'.", header.descr ) );
                return false;
            }
            if( header.fortran_order )
            {
                set_error( error, "Expected a C-order (pixel by pixel) matrix, found Fortran order." );
                return false;
            }
            if( header.shape.size() != 2 )
            {
                set_error( error, std::format( "Expected a 2-D matrix, found {} dimensions.", header.shape.size() ) );
                return false;
            }
            return true;
        }

        std::shared_ptr<MappedFile> map_file( const std::filesystem::path& filepath, bool writable, bool create, size_t size, std::string* error )
        {
            auto mapped = std::make_shared<MappedFile>();

            const auto access = writable ? ( GENERIC_READ | GENERIC_WRITE ) : GENERIC_READ;
            const auto disposition = create ? CREATE_ALWAYS : OPEN_EXISTING;
            mapped->file = CreateFileW( filepath.wstring().c_str(), access, FILE_SHARE_READ, nullptr, disposition, FILE_ATTRIBUTE_NORMAL, nullptr );
            if( mapped->file == INVALID_HANDLE_VALUE )
            {
                set_error( error, last_error_message( std::format( "Opening '{}'", filepath.string() ) ) );
                return nullptr;
            }

            if( !create )
            {
                auto file_size = LARGE_INTEGER {};
                if( !GetFileSizeEx( mapped->file, &file_size ) )
                {
                    set_error( error, last_error_message( "Reading the file size" ) );
                    return nullptr;
                }
                size = static_cast<size_t>( file_size.QuadPart );
            }
            if( size == 0 )
            {
                set_error( error, std::format( "'{}' is empty.", filepath.string() ) );
                return nullptr;
            }
            mapped->size = size;

            // Mapping a larger size than the file has extends the file
            const auto protection = writable ? PAGE_READWRITE : PAGE_READONLY;
            mapped->mapping = CreateFileMappingW( mapped->file, nullptr, protection, static_cast<DWORD>( static_cast<uint64_t>( size ) >> 32 ), static_cast<DWORD>( size & 0xFFFFFFFFull ), nullptr );
            if( !mapped->mapping )
            {
                set_error( error, last_error_message( std::format( "Mapping '{}' ({} bytes)", filepath.string(), size ) ) );
                return nullptr;
            }

            mapped->view = MapViewOfFile( mapped->mapping, writable ? FILE_MAP_WRITE : FILE_MAP_READ, 0, 0, 0 );
            if( !mapped->view )
            {
                set_error( error, last_error_message( std::format( "Mapping a view of '{}'", filepath.string() ) ) );
                return nullptr;
            }
            return mapped;
        }
    }

    std::optional<NpyHeader> read_npy_header( const std::filesystem::path& filepath, std::string* error )
    {
        auto local_error = std::string {};
        if( !error )
        {
            error = &local_error;
        }

        auto stream = std::ifstream { filepath, std::ios::binary };
        if( !stream )
        {
            set_error( error, std::format( "Cannot open '{}'.", filepath.string() ) );
            return std::nullopt;
        }

        auto bytes = std::string( 4096, '\0' );
        stream.read( bytes.data(), static_cast<std::streamsize>( bytes.size() ) );
        bytes.resize( static_cast<size_t>( stream.gcount() ) );

        auto required = size_t { 0 };
        auto ignored = std::string {};
        if( auto header = parse_header_bytes( bytes.data(), bytes.size(), &ignored, &required ) )
        {
            return header;
        }
        if( required > bytes.size() )
        {
            // Long header: read all of it
            stream.clear();
            stream.seekg( 0 );
            bytes.assign( required, '\0' );
            stream.read( bytes.data(), static_cast<std::streamsize>( required ) );
            bytes.resize( static_cast<size_t>( stream.gcount() ) );
        }
        auto header = parse_header_bytes( bytes.data(), bytes.size(), error );
        if( !header )
        {
            Console::error( std::format( "Reading '{}': {}", filepath.string(), *error ) );
        }
        return header;
    }

    std::string make_npy_header( size_t rows, size_t columns )
    {
        auto dictionary = std::format( "{{'descr': '<f4', 'fortran_order': False, 'shape': ({}, {}), }}", rows, columns );

        // Version 1 header: magic, version, 2-byte length, dictionary padded with spaces and
        // ended by a newline so that the data starts at a multiple of 64 bytes.
        const auto prefix = size_t { 10 };
        auto total = prefix + dictionary.size() + 1;
        const auto padding = ( 64 - total % 64 ) % 64;
        dictionary.append( padding, ' ' );
        dictionary.push_back( '\n' );
        total = prefix + dictionary.size();

        auto header = std::string {};
        header.reserve( total );
        header.append( magic, magic_size );
        header.push_back( static_cast<char>( 1 ) );
        header.push_back( static_cast<char>( 0 ) );
        header.push_back( static_cast<char>( dictionary.size() & 0xFF ) );
        header.push_back( static_cast<char>( ( dictionary.size() >> 8 ) & 0xFF ) );
        header.append( dictionary );
        return header;
    }

    Matrix<float> create_matrix( const std::filesystem::path& filepath, size_t rows, size_t columns )
    {
        if( filepath.has_parent_path() )
        {
            auto ignored = std::error_code {};
            std::filesystem::create_directories( filepath.parent_path(), ignored );
        }

        const auto header = make_npy_header( rows, columns );
        const auto size = header.size() + rows * columns * sizeof( float );

        auto error = std::string {};
        const auto mapped = map_file( filepath, true, true, size, &error );
        if( !mapped )
        {
            throw std::runtime_error( error );
        }

        std::memcpy( mapped->view, header.data(), header.size() );
        auto* values = reinterpret_cast<float*>( static_cast<char*>( mapped->view ) + header.size() );
        return Matrix<float>::from_external( { rows, columns }, values, mapped );
    }

    std::optional<Matrix<float>> open_matrix( const std::filesystem::path& filepath, bool writable, std::string* error )
    {
        auto local_error = std::string {};
        if( !error )
        {
            error = &local_error;
        }

        const auto header = read_npy_header( filepath, error );
        if( !header )
        {
            return std::nullopt;
        }
        if( !is_float32_matrix( *header, error ) )
        {
            Console::error( std::format( "Opening '{}': {}", filepath.string(), *error ) );
            return std::nullopt;
        }

        const auto rows = header->shape[0];
        const auto columns = header->shape[1];
        const auto required = header->data_offset + rows * columns * sizeof( float );

        const auto mapped = map_file( filepath, writable, false, 0, error );
        if( !mapped )
        {
            Console::error( *error );
            return std::nullopt;
        }
        if( mapped->size < required )
        {
            set_error( error, std::format( "'{}' is shorter ({} bytes) than its header says ({} bytes).", filepath.string(), mapped->size, required ) );
            Console::error( *error );
            return std::nullopt;
        }

        auto* values = reinterpret_cast<float*>( static_cast<char*>( mapped->view ) + header->data_offset );
        return Matrix<float>::from_external( { rows, columns }, values, mapped );
    }

    bool write_matrix( const std::filesystem::path& filepath, const Matrix<float>& matrix )
    {
        auto stream = std::ofstream { filepath, std::ios::binary | std::ios::trunc };
        if( !stream )
        {
            Console::error( std::format( "Cannot write '{}'.", filepath.string() ) );
            return false;
        }

        const auto header = make_npy_header( matrix.dimensions()[0], matrix.dimensions()[1] );
        stream.write( header.data(), static_cast<std::streamsize>( header.size() ) );

        // Write in chunks of 64 MB; a single write of several GB is not reliable
        const auto* bytes = reinterpret_cast<const char*>( matrix.data() );
        const auto total = matrix.bytes();
        const auto chunk = size_t { 64 } << 20;
        for( size_t offset = 0; offset < total && stream; offset += chunk )
        {
            stream.write( bytes + offset, static_cast<std::streamsize>( std::min( chunk, total - offset ) ) );
        }
        if( !stream )
        {
            Console::error( std::format( "Writing '{}' failed.", filepath.string() ) );
            return false;
        }
        return true;
    }

    void flush( const Matrix<float>& matrix )
    {
        if( matrix.is_external() && matrix.data() )
        {
            FlushViewOfFile( matrix.data(), matrix.bytes() );
        }
    }

    Matrix<float> allocate_matrix( size_t rows, size_t columns )
    {
        return Matrix<float>::allocate( { rows, columns } );
    }
}
