#pragma once
#include "database.hpp"
#include "embedding.hpp"
#include "utility.hpp"

#include <qoffscreensurface.h>
#include <qopenglbuffer.h>
#include <qopenglcontext.h>
#include <qopenglframebufferobject.h>
#include <qopenglfunctions_4_5_core.h>
#include <qopenglshaderprogram.h>
#include <qopenglvertexarrayobject.h>

#include <qwidget.h>

class QMenu;
class QPainter;

struct RENDERDOC_API_1_6_0;

// ----- EmbeddingRenderer ----- //

class EmbeddingRenderer : public QObject
{
public:
    static constexpr uint32_t default_texture_size = 1024;

    EmbeddingRenderer();

    int texture_size() const noexcept;
    void update_texture_size( int texture_size );

    // How points are coloured: by their element's segment, by update_point_colors, or one colour
    enum class PointColors
    {
        eSegments,
        ePerPoint,
        eUniform
    };

    void update_points( const std::vector<vec2<float>>& point_positions, const std::vector<uint32_t>& point_indices );
    void update_segmentation( Array<uint32_t> segmentation_numbers, Array<vec4<float>> segment_colors );
    void update_point_colors( Array<vec4<float>> point_colors );

    QImage render( const QMatrix4x4& projection_matrix, GLfloat point_size, bool use_point_colors );
    // Renders the points [first, first + count) only (an empty image if there are none)
    QImage render( const QMatrix4x4& projection_matrix, GLfloat point_size, PointColors colors, uint32_t first, uint32_t count, vec4<float> uniform_color = { 0.0f, 0.0f, 0.0f, 1.0f } );
    Array<uint32_t> update_segmentation( const QMatrix4x4& projection_matrix, const Array<vec2<float>>& selection_polygon, uint32_t segment_number );

private:
    QOpenGLContext _context;
    QOffscreenSurface _surface;
    QOpenGLFunctions_4_5_Core* _functions = nullptr;
    RENDERDOC_API_1_6_0* _renderdoc = nullptr;

    QOpenGLVertexArrayObject _vertex_array_object;

    int _texture_size = EmbeddingRenderer::default_texture_size;
    uint32_t _point_count = 0;
    std::unique_ptr<QOpenGLFramebufferObject> _framebuffer;

    struct
    {
        QOpenGLBuffer point_positions;
        QOpenGLBuffer point_indices;
        QOpenGLBuffer segmentation_numbers;
        QOpenGLBuffer segment_colors;
        QOpenGLBuffer point_colors;
        QOpenGLBuffer selection_polygon;
    } _buffers;

    struct
    {
        QOpenGLShaderProgram render_points;
        QOpenGLShaderProgram postprocessing;
        QOpenGLShaderProgram render_selection_polygon;
        QOpenGLShaderProgram update_segmentation;
    } _shader_programs;

    GLint _maximum_compute_work_group_size = 0;
};

// ----- EmbeddingViewer ----- //

class EmbeddingViewer : public QWidget
{
    Q_OBJECT
public:
    enum class ColoringMode
    {
        eSegmentation,
        eFalseColoring,
        eSample,
    };

    enum class InteractionMode
    {
        eNone,
        eGrowSegment,
        eShrinkSegment,
    };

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
        uint32_t nearest_neighbor( vec2<float> point );

    private:
        uint32_t construct_partitions_recursive( Partition::Axis axis, uint32_t begin, uint32_t end );

        const std::vector<vec2<float>>& _points;
        std::vector<uint32_t> _indices;
        std::vector<Partition> _partitions;
    };

    EmbeddingViewer( Database& database );

    void resizeEvent( QResizeEvent* event ) override;
    void paintEvent( QPaintEvent* event ) override;
    void wheelEvent( QWheelEvent* event ) override;

    void mousePressEvent( QMouseEvent* event ) override;
    void mouseReleaseEvent( QMouseEvent* event ) override;

    void mouseMoveEvent( QMouseEvent* event ) override;
    void leaveEvent( QEvent* event ) override;

    double world_to_screen_x( double value ) const;
    double world_to_screen_y( double value ) const;
    QPointF world_to_screen( const QPointF& world ) const;

    double screen_to_world_x( double value ) const;
    double screen_to_world_y( double value ) const;
    QPointF screen_to_world( const QPointF& screen ) const;

signals:
    void request_channels_embedding() const;

private:
    void update_coloring();
    void reset_projection_matrix();
    void import_embedding( const std::filesystem::path& filepath );
    void create_screenshot( uint32_t scaling ) const;

    // Projected embeddings (plan Phase 4)
    // Collects the points to draw: those of visible samples, in the shown layers, training first
    void update_points();
    QImage render_points( double extent, uint32_t texture_size ) const;
    GLfloat adjusted_point_size( GLfloat point_size, double extent, uint32_t texture_size ) const;
    bool is_drawn( uint32_t element_index ) const;
    void populate_embedding_menu( QMenu& menu );
    void draw_sample_legend( QPainter& painter, const QRect& content_rectangle ) const;
    void export_embedding();
    void show_description();
    void project_samples();
    void transfer_segments();
    void create_ood_feature();

    Database& _database;

    ColoringMode _coloring = ColoringMode::eSegmentation;

    std::unique_ptr<EmbeddingRenderer> _renderer;
    bool _scatterplot_image_valid = false;
    QImage _scatterplot_image;

    QMatrix4x4 _projection_matrix;
    GLfloat _point_size = 1.0f;

    // Points drawn: training layer first ([0, _training_count)), then projected points
    std::vector<vec2<float>> _drawn_positions;
    std::vector<uint32_t> _drawn_elements;
    uint32_t _training_count = 0;
    std::unique_ptr<Embedding::SearchTree> _search_tree;    // over _drawn_positions

    bool _show_training = true;
    bool _show_projected = true;
    bool _grey_training = false;
    GLfloat _projected_point_size = 1.0f;

    QPointF _cursor_position { -1.0, -1.0 };
    QPolygonF _selection_polygon;
    InteractionMode _selection_mode = InteractionMode::eNone;
};