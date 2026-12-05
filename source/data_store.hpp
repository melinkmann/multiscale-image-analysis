#pragma once
#include "tensor.hpp"

#include <filesystem>
#include <optional>
#include <string>
#include <vector>

// Memory-mapped float32 matrices in NumPy's .npy format (plan section 4.1).
//
// A technique's combined data lives in one file, pixel by pixel (C order, rows are pixels, columns
// are channels), so `numpy.load( path, mmap_mode="r" )` reads it directly. The matrices returned
// here refer to the mapping and keep it open; the file is closed when the last of them is gone.
namespace data_store
{
    struct NpyHeader
    {
        std::string descr;              // for example "<f4"
        bool fortran_order = false;
        std::vector<size_t> shape;
        size_t data_offset = 0;         // bytes from the start of the file to the first value
    };

    // Parses the header of a .npy file (format versions 1, 2 and 3). Returns std::nullopt and
    // sets `error` if the file is not a .npy file.
    std::optional<NpyHeader> read_npy_header( const std::filesystem::path& filepath, std::string* error = nullptr );

    // The header bytes NumPy would write for a C-order float32 matrix, padded to 64 bytes.
    std::string make_npy_header( size_t rows, size_t columns );

    // Creates (or replaces) a file holding a rows x columns float32 matrix and maps it for writing.
    // The values are not initialised; callers write every row.
    Matrix<float> create_matrix( const std::filesystem::path& filepath, size_t rows, size_t columns );

    // Maps an existing file. It must be a 2-D, C-order, little-endian float32 matrix.
    std::optional<Matrix<float>> open_matrix( const std::filesystem::path& filepath, bool writable, std::string* error = nullptr );

    // Writes a matrix held in memory to a .npy file.
    bool write_matrix( const std::filesystem::path& filepath, const Matrix<float>& matrix );

    // Writes changed pages of a mapped matrix back to disk. Does nothing for matrices in memory.
    void flush( const Matrix<float>& matrix );

    // Allocates a matrix in memory, for projects that are not saved yet.
    Matrix<float> allocate_matrix( size_t rows, size_t columns );
}
