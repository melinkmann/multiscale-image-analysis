#pragma once
#include "python.hpp"
#include "utility.hpp"

#include <filesystem>
#include <optional>

#include <qobject.h>
#include <qsharedpointer.h>
#include <qstring.h>

// ----- Embedding ----- //

class Embedding : public QObject
{
    Q_OBJECT
public:
    class SearchTree
    {
    public:
        struct Partition
        {
            uint32_t begin { 0 };
            uint32_t end { 0 };

            enum Axis { eNone, eX, eY } axis { eNone };
            float value { 0.0f };
            uint32_t lower { 0 };
            uint32_t upper { 0 };
        };

        SearchTree( const std::vector<vec2<float>>& points );

        const std::vector<vec2<float>>& points() const noexcept;
        uint32_t nearest_neighbor( vec2<float> point ) const;

    private:
        uint32_t construct_partitions_recursive( Partition::Axis axis, uint32_t begin, uint32_t end );

        const std::vector<vec2<float>>& _points;
        std::vector<uint32_t> _indices;
        std::vector<Partition> _partitions;
    };

    // Points of a projected embedding (plan Phase 4): the pixels it was trained on, and pixels
    // placed into it afterwards
    enum Layer : uint8_t
    {
        eTraining = 0,
        eProjected = 1
    };

    // Points are kept in increasing element index order (code using embeddings relies on it);
    // they are sorted here if needed. `layers` may be empty: all points are training points.
    Embedding( std::vector<uint32_t> indices, std::vector<vec2<float>> coordinates, std::vector<uint8_t> layers = {} );

    const std::vector<uint32_t>& indices() const noexcept;
    const std::vector<vec2<float>>& coordinates() const noexcept;
    // Layer of every point
    const std::vector<uint8_t>& layers() const noexcept;
    bool has_projection() const noexcept;
    // Point of an element, if the element is in the embedding
    std::optional<uint32_t> point_index( uint32_t element_index ) const;

    // How the embedding was made (JSON text), if known
    const QString& description() const noexcept;
    void update_description( const QString& description );

    // Files: .mia (MIA's binary format, with the model if `include_model`) or .csv (element
    // index, x, y and, if there are projected points, the layer). Older .mia files (without
    // layers and settings) still load. Return an error message on failure.
    std::optional<QString> save( const std::filesystem::path& filepath, bool include_model ) const;
    static QSharedPointer<Embedding> load( const std::filesystem::path& filepath, QString& error );

    void update_model( py::object model ) noexcept;
    py::object model() const noexcept;

    const SearchTree& search_tree() const noexcept;

signals:
    void model_changed( py::object model ) const;

private:
    std::vector<uint32_t> _indices;
    std::vector<vec2<float>> _coordinates;
    std::vector<uint8_t> _layers;
    QString _description;
    py::object _model { py::none {} };

    std::unique_ptr<SearchTree> _search_tree;
};