#include "embedding_viewer.hpp"

#include "embedding_creator.hpp"
#include "embedding_pipeline.hpp"
#include "feature.hpp"
#include "renderdoc_app.h"
#include "sample_layout.hpp"
#include "segment_selector.hpp"

#include <map>

#include <qactiongroup.h>
#include <qapplication.h>
#include <qbuffer.h>
#include <qclipboard.h>
#include <qevent.h>
#include <qfiledialog.h>
#include <qmessagebox.h>
#include <qmenu.h>
#include <qmimedata.h>
#include <qcombobox.h>
#include <qfontdatabase.h>
#include <qformlayout.h>
#include <qlabel.h>
#include <qlistwidget.h>
#include <qopenglversionfunctionsfactory.h>
#include <qpainter.h>
#include <qplaintextedit.h>
#include <qpushbutton.h>
#include <qspinbox.h>
#include <qvector4d.h>

#define NOMINMAX
#include <windows.h>

// ----- EmbeddingRenderer ----- //

EmbeddingRenderer::EmbeddingRenderer()
{
    auto surface_format = QSurfaceFormat {};
    surface_format.setProfile( QSurfaceFormat::CoreProfile );
    surface_format.setVersion( 4, 5 );

    _context.setFormat( surface_format );
    _context.create();

    _surface.setFormat( surface_format );
    _surface.create();

    _context.makeCurrent( &_surface );
    _functions = QOpenGLVersionFunctionsFactory::get<QOpenGLFunctions_4_5_Core>( &_context );
    _functions->initializeOpenGLFunctions();

    if( const auto module = GetModuleHandleA( "renderdoc.dll" ) )
    {
        const auto RENDERDOC_GetAPI = (pRENDERDOC_GetAPI) GetProcAddress( module, "RENDERDOC_GetAPI" );
        RENDERDOC_GetAPI( eRENDERDOC_API_Version_1_1_2, (void**) &_renderdoc );
    }

    _vertex_array_object.create();
    _vertex_array_object.bind();

    auto framebuffer_format = QOpenGLFramebufferObjectFormat {};
    framebuffer_format.setAttachment( QOpenGLFramebufferObject::NoAttachment );
    framebuffer_format.setInternalTextureFormat( GL_RGBA32F );
    _framebuffer.reset( new QOpenGLFramebufferObject( QSize { _texture_size, _texture_size }, framebuffer_format ) );

    float border_color[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    _functions->glBindTexture( GL_TEXTURE_2D, _framebuffer->texture() );
    _functions->glTexParameteri( GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_BORDER );
    _functions->glTexParameteri( GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_BORDER );
    _functions->glTexParameterfv( GL_TEXTURE_2D, GL_TEXTURE_BORDER_COLOR, border_color );

    _shader_programs.render_points.create();
    _shader_programs.render_points.addShaderFromSourceCode( QOpenGLShader::Vertex, R"(
        #version 450
        
        layout( location = 0 ) uniform mat4 projection_matrix;
        layout( location = 1 ) uniform float point_size;
        layout( location = 2 ) uniform bool use_point_colors;
        layout( location = 3 ) uniform bool use_uniform_color;
        layout( location = 4 ) uniform vec4 uniform_color;

        layout( binding = 0 ) restrict readonly buffer PointPositionsBuffer
        {
            vec2 point_positions[];
        };
        layout( std430, binding = 1 ) restrict readonly buffer PointIndicesBuffer
        {
            uint point_indices[];
        };
        layout( std430, binding = 2 ) restrict readonly buffer SegmentationNumbersBuffer
        {
            uint segmentation_numbers[];
        };
        layout( binding = 3 ) restrict readonly buffer SegmentationColorsBuffer
        {
            vec4 segmentation_colors[];
        };
        layout( binding = 4 ) restrict readonly buffer PointColorsBuffer
        {
            vec4 point_colors[];
        };

        layout( location = 0 ) out vec4 color_output;

        void main()
        {
            gl_Position     = projection_matrix * vec4( point_positions[gl_VertexID], 0.0, 1.0 );
            gl_PointSize    = point_size;

            if( use_uniform_color )
            {
                color_output = uniform_color;
            }
            else if( use_point_colors )
            {
                color_output = point_colors[gl_VertexID];
            }
            else
            {
                const uint point_index      = point_indices[gl_VertexID];
                const uint segment_number   = segmentation_numbers[point_index];
                color_output                = segmentation_colors[segment_number];
            }
        }
    )" );
    _shader_programs.render_points.addShaderFromSourceCode( QOpenGLShader::Fragment, R"(
        #version 450
        
        layout( location = 0 ) in vec4 color_input;
        layout( location = 0 ) out vec4 color_output;

        void main()
        {
            const vec2 coordinates = gl_PointCoord - vec2( 0.5 );
            const float distance = length( coordinates );
            if( distance > 0.5 )
                discard;

            color_output = vec4( 1.0 - color_input.rgb, 1.0 );
        }
    )" );
    _shader_programs.render_points.link();

    _shader_programs.postprocessing.create();
    _shader_programs.postprocessing.addShaderFromSourceCode( QOpenGLShader::Compute, R"(
        #version 450

        layout(local_size_x = 16, local_size_y = 16) in;

        layout(rgba32f) uniform image2D image;

        void main() {
            const ivec2 coordinates     = ivec2( gl_GlobalInvocationID.xy );
            const vec4 color_input      = imageLoad( image, coordinates );
            const vec4 color_output     = vec4( 1.0 - color_input.rgb / ( 1.0 + color_input.a ), color_input.a );
            imageStore( image, coordinates, color_output );
        }
    )" );
    _shader_programs.postprocessing.link();

    _shader_programs.render_selection_polygon.create();
    _shader_programs.render_selection_polygon.addShaderFromSourceCode( QOpenGLShader::Vertex, R"(
        #version 450
        
        layout( location = 0 ) uniform mat4 projection_matrix;
        layout( binding = 0 ) restrict readonly buffer PointPositionsBuffer
        {
            vec2 point_positions[];
        };

        void main()
        {
            gl_Position = projection_matrix * vec4( point_positions[gl_VertexID], 0.0, 1.0 );
        }
    )" );
    _shader_programs.render_selection_polygon.addShaderFromSourceCode( QOpenGLShader::Fragment, R"(
        #version 450

        layout( location = 0 ) out vec4 color_output;

        void main()
        {
            color_output = vec4( 1.0 );
        }
    )" );
    _shader_programs.render_selection_polygon.link();

    auto update_segmentation_shader_code = std::string { R"(
        #version 450

        layout( local_size_x = WORK_GROUP_SIZE_X ) in;
        layout( location = 0 ) uniform mat4 projection_matrix;
        layout( location = 1 ) uniform uint point_count;
        layout( location = 2 ) uniform uint segment_number;
        layout( binding = 0 ) restrict readonly buffer PointPositionsBuffer
        {
            vec2 point_positions[];
        };
        layout( std430, binding = 1 ) restrict readonly buffer PointIndicesBuffer
        {
            uint point_indices[];
        };
        layout( std430, binding = 2 ) restrict buffer SegmentationNumbersBuffer
        {
            uint segmentation_numbers[];
        };
        layout( binding = 3 ) uniform sampler2D selection_texture;

        void main()
        {
            const uint index = uint( gl_GlobalInvocationID );
            if( index < point_count )
            {
                const vec2 position = ( projection_matrix * vec4( point_positions[index], 0.0, 1.0 ) ).xy;
                const vec2 texture_position = ( position + 1.0 ) / 2.0;

                if( texture( selection_texture, texture_position ).x != 0.0 )
                {
                    segmentation_numbers[point_indices[index]] = segment_number;
                }
            }
        }
    )" };
    const auto token = std::string { "WORK_GROUP_SIZE_X" };
    _functions->glGetIntegeri_v( GL_MAX_COMPUTE_WORK_GROUP_SIZE, 0, &_maximum_compute_work_group_size );
    update_segmentation_shader_code.replace( update_segmentation_shader_code.find( token ), token.length(), std::to_string( _maximum_compute_work_group_size ) );

    _shader_programs.update_segmentation.create();
    _shader_programs.update_segmentation.addShaderFromSourceCode( QOpenGLShader::Compute, update_segmentation_shader_code.data() );
    _shader_programs.update_segmentation.link();

    _buffers.point_positions.create();
    _buffers.point_indices.create();
    _buffers.segmentation_numbers.create();
    _buffers.segment_colors.create();
    _buffers.point_colors.create();
    _buffers.selection_polygon.create();
}

int EmbeddingRenderer::texture_size() const noexcept
{
    return _texture_size;
}
void EmbeddingRenderer::update_texture_size( int texture_size )
{
    _texture_size = texture_size;

    _context.makeCurrent( &_surface );
    auto framebuffer_format = QOpenGLFramebufferObjectFormat {};
    framebuffer_format.setAttachment( QOpenGLFramebufferObject::NoAttachment );
    framebuffer_format.setInternalTextureFormat( GL_RGBA32F );
    _framebuffer.reset( new QOpenGLFramebufferObject( QSize { _texture_size, _texture_size }, framebuffer_format ) );

    float border_color[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    _functions->glBindTexture( GL_TEXTURE_2D, _framebuffer->texture() );
    _functions->glTexParameteri( GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_BORDER );
    _functions->glTexParameteri( GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_BORDER );
    _functions->glTexParameterfv( GL_TEXTURE_2D, GL_TEXTURE_BORDER_COLOR, border_color );

    _context.doneCurrent();
}
void EmbeddingRenderer::update_points( const std::vector<vec2<float>>& point_positions, const std::vector<uint32_t>& point_indices )
{
    _context.makeCurrent( &_surface );

    _buffers.point_positions.bind();
    _buffers.point_positions.allocate( point_positions.data(), static_cast<int>( point_positions.size() * sizeof( vec2<float> ) ) );

    _buffers.point_indices.bind();
    _buffers.point_indices.allocate( point_indices.data(), static_cast<int>( point_indices.size() * sizeof( uint32_t ) ) );

    _point_count = static_cast<uint32_t>( point_positions.size() );
    _context.doneCurrent();
}
void EmbeddingRenderer::update_segmentation( Array<uint32_t> segmentation_numbers, Array<vec4<float>> segment_colors )
{
    _context.makeCurrent( &_surface );

    _buffers.segmentation_numbers.bind();
    _buffers.segmentation_numbers.allocate( segmentation_numbers.data(), static_cast<int>( segmentation_numbers.size() * sizeof( uint32_t ) ) );

    _buffers.segment_colors.bind();
    _buffers.segment_colors.allocate( segment_colors.data(), static_cast<int>( segment_colors.size() * sizeof( vec4<float> ) ) );

    _context.doneCurrent();
}
void EmbeddingRenderer::update_point_colors( Array<vec4<float>> point_colors )
{
    _context.makeCurrent( &_surface );

    _buffers.point_colors.bind();
    _buffers.point_colors.allocate( point_colors.data(), static_cast<int>( point_colors.size() * sizeof( vec4<float> ) ) );

    _context.doneCurrent();
}

QImage EmbeddingRenderer::render( const QMatrix4x4& projection_matrix, GLfloat point_size, bool use_point_colors )
{
    return this->render( projection_matrix, point_size, use_point_colors ? PointColors::ePerPoint : PointColors::eSegments, 0, _point_count );
}
QImage EmbeddingRenderer::render( const QMatrix4x4& projection_matrix, GLfloat point_size, PointColors colors, uint32_t first, uint32_t count, vec4<float> uniform_color )
{
    first = std::min( first, _point_count );
    count = std::min( count, _point_count - first );
    if( !count )
    {
        return QImage {};
    }

    _context.makeCurrent( &_surface );

    // if( _renderdoc ) _renderdoc->StartFrameCapture( nullptr, nullptr );

    _vertex_array_object.bind();

    _framebuffer->bind();
    _functions->glViewport( 0, 0, _texture_size, _texture_size );
    _functions->glClearColor( 0.0f, 0.0f, 0.0f, 0.0f );
    _functions->glClear( GL_COLOR_BUFFER_BIT );

    const auto use_point_colors = colors == PointColors::ePerPoint;
    _shader_programs.render_points.bind();
    _shader_programs.render_points.setUniformValue( "projection_matrix", projection_matrix );
    _shader_programs.render_points.setUniformValue( "point_size", point_size );
    _shader_programs.render_points.setUniformValue( "use_point_colors", use_point_colors );
    _shader_programs.render_points.setUniformValue( "use_uniform_color", colors == PointColors::eUniform );
    _shader_programs.render_points.setUniformValue( "uniform_color", QVector4D { uniform_color.x, uniform_color.y, uniform_color.z, uniform_color.w } );

    _functions->glBindBufferBase( GL_SHADER_STORAGE_BUFFER, 0, _buffers.point_positions.bufferId() );
    _functions->glBindBufferBase( GL_SHADER_STORAGE_BUFFER, 1, _buffers.point_indices.bufferId() );
    _functions->glBindBufferBase( GL_SHADER_STORAGE_BUFFER, 2, _buffers.segmentation_numbers.bufferId() );
    _functions->glBindBufferBase( GL_SHADER_STORAGE_BUFFER, 3, _buffers.segment_colors.bufferId() );
    if( use_point_colors )
    {
        _functions->glBindBufferBase( GL_SHADER_STORAGE_BUFFER, 4, _buffers.point_colors.bufferId() );
    }

    _functions->glEnable( GL_PROGRAM_POINT_SIZE );
    _functions->glEnable( GL_BLEND );
    _functions->glBlendFunc( GL_ONE, GL_ONE );

    // gl_VertexID starts at `first`, so the buffers are indexed as for a full draw
    _functions->glDrawArrays( GL_POINTS, static_cast<GLint>( first ), static_cast<GLsizei>( count ) );

    _shader_programs.postprocessing.bind();
    _functions->glBindImageTexture( 0, _framebuffer->texture(), 0, GL_FALSE, 0, GL_READ_WRITE, GL_RGBA32F );
    _functions->glDispatchCompute( _texture_size / 16, _texture_size / 16, 1 );
    _functions->glMemoryBarrier( GL_SHADER_IMAGE_ACCESS_BARRIER_BIT );

    // if( _renderdoc ) _renderdoc->EndFrameCapture( nullptr, nullptr );

    const auto image = _framebuffer->toImage();

    _framebuffer->release();
    _context.doneCurrent();

    return image;
}
Array<uint32_t> EmbeddingRenderer::update_segmentation( const QMatrix4x4& projection_matrix, const Array<vec2<float>>& selection_polygon, uint32_t segment_number )
{
    _context.makeCurrent( &_surface );

    if( _renderdoc )
    {
        _renderdoc->StartFrameCapture( nullptr, nullptr );
    }

    _buffers.segmentation_numbers.bind();
    const auto element_count = static_cast<uint32_t>( _buffers.segmentation_numbers.size() / sizeof( uint32_t ) );

    _buffers.point_positions.bind();
    const auto point_count = static_cast<GLsizei>( _buffers.point_positions.size() / sizeof( vec2<float> ) );

    _buffers.selection_polygon.bind();
    _buffers.selection_polygon.allocate( selection_polygon.data(), static_cast<int>( selection_polygon.size() * sizeof( vec2<float> ) ) );

    _vertex_array_object.bind();

    _framebuffer->bind();
    _functions->glViewport( 0, 0, _texture_size, _texture_size );
    _functions->glClearColor( 0.0f, 0.0f, 0.0f, 0.0f );
    _functions->glClear( GL_COLOR_BUFFER_BIT );

    _shader_programs.render_selection_polygon.bind();
    _functions->glUniformMatrix4fv( 0, 1, false, projection_matrix.data() );
    _functions->glBindBufferBase( GL_SHADER_STORAGE_BUFFER, 0, _buffers.selection_polygon.bufferId() );

    _functions->glEnable( GL_BLEND );
    _functions->glBlendFunc( GL_ONE_MINUS_DST_COLOR, GL_ZERO );

    _functions->glDrawArrays( GL_TRIANGLE_FAN, 0, static_cast<GLsizei>( selection_polygon.size() ) );

    _shader_programs.update_segmentation.bind();
    _functions->glUniformMatrix4fv( 0, 1, false, projection_matrix.data() );
    _functions->glUniform1ui( 1, point_count );
    _functions->glUniform1ui( 2, segment_number );
    _functions->glBindBufferBase( GL_SHADER_STORAGE_BUFFER, 0, _buffers.point_positions.bufferId() );
    _functions->glBindBufferBase( GL_SHADER_STORAGE_BUFFER, 1, _buffers.point_indices.bufferId() );
    _functions->glBindBufferBase( GL_SHADER_STORAGE_BUFFER, 2, _buffers.segmentation_numbers.bufferId() );

    _functions->glActiveTexture( GL_TEXTURE3 );
    _functions->glBindTexture( GL_TEXTURE_2D, _framebuffer->texture() );

    const auto work_group_count = static_cast<int>( std::ceil( static_cast<double>( point_count ) / _maximum_compute_work_group_size ) );
    _functions->glDispatchCompute( work_group_count, 1, 1 );
    _functions->glMemoryBarrier( GL_SHADER_STORAGE_BARRIER_BIT );

    auto segmentation_numbers = Array<uint32_t>::allocate( element_count );
    _buffers.segmentation_numbers.bind();
    _buffers.segmentation_numbers.read( 0, segmentation_numbers.data(), static_cast<int>( element_count * sizeof( uint32_t ) ) );

    if( _renderdoc )
    {
        _renderdoc->EndFrameCapture( nullptr, nullptr );
    }

    _framebuffer->release();
    _context.doneCurrent();

    return segmentation_numbers;
}

// ----- EmbeddingViewer ----- //

EmbeddingViewer::EmbeddingViewer( Database& database ) : _database { database }, _renderer { new EmbeddingRenderer }
{
    this->setMouseTracking( true );

    const auto segmentation = _database.segmentation();
    QObject::connect( segmentation.get(), &Segmentation::segment_count_changed, this, &EmbeddingViewer::update_coloring );
    QObject::connect( segmentation.get(), &Segmentation::element_colors_changed, this, &EmbeddingViewer::update_coloring );

    const auto colormap_embedding = _database.colormap_embedding();
    QObject::connect( colormap_embedding.get(), &ColormapEmbedding::colors_changed, this, &EmbeddingViewer::update_coloring );

    QObject::connect( &_database, &Database::embedding_changed, this, &EmbeddingViewer::update_points );
    QObject::connect( &_database, &Database::highlighted_element_index_changed, this, qOverload<>( &QWidget::update ) );

    // Several samples: points of hidden samples are not drawn; colouring by sample
    if( const auto sample_layout = _database.sample_layout() )
    {
        QObject::connect( sample_layout.get(), &SampleLayout::visibility_changed, this, &EmbeddingViewer::update_points );
        QObject::connect( sample_layout.get(), &SampleLayout::layout_changed, this, &EmbeddingViewer::update_points );
        QObject::connect( sample_layout.get(), &SampleLayout::samples_changed, this, &EmbeddingViewer::update_coloring );
    }

    this->update_points();
}

void EmbeddingViewer::resizeEvent( QResizeEvent* event )
{
    QWidget::resizeEvent( event );
    this->reset_projection_matrix();
}
void EmbeddingViewer::paintEvent( QPaintEvent* event )
{
    auto painter = QPainter { this };
    painter.setRenderHint( QPainter::Antialiasing );

    const auto extent = std::min( this->width(), this->height() ) - 20;
    const auto center = this->rect().center();
    auto content_rectangle = QRect {};
    content_rectangle.setSize( QSize { extent, extent } );
    content_rectangle.moveCenter( center );

    const auto embedding = _database.embedding();
    if( !embedding )
    {
        painter.setPen( Qt::black );
        painter.setBrush( Qt::NoBrush );
        painter.drawRect( content_rectangle );
        painter.drawText( content_rectangle, Qt::AlignCenter, "Right-click > Embedding > Create" );
        return;
    }

    const auto& coordinates = embedding->coordinates();

    // Render scatterplot
    if( !_scatterplot_image_valid )
    {
        _scatterplot_image = this->render_points( static_cast<double>( extent ), static_cast<uint32_t>( _renderer->texture_size() ) );
        _scatterplot_image_valid = true;
    }

    painter.setCompositionMode( QPainter::CompositionMode_Source );
    painter.drawImage( content_rectangle, _scatterplot_image );
    painter.setCompositionMode( QPainter::CompositionMode_SourceOver );

    // Render highlighted element
    if( const auto element_index = _database.highlighted_element_index(); element_index.has_value() && this->is_drawn( *element_index ) )
    {
        if( const auto point_index = embedding->point_index( *element_index ) )
        {
            const auto position = coordinates[*point_index];
            const auto screen = this->world_to_screen( QPointF { position.x, position.y } );
            const auto projected = embedding->layers()[*point_index] == Embedding::eProjected;

            auto color = QColor { 230, 230, 230, 255 };

            if( !projected && _grey_training && _training_count < _drawn_positions.size() )
            {
                color = QColor { 178, 178, 178, 255 };
            }
            else if( _coloring == ColoringMode::eSegmentation )
            {
                const auto segment_number   = _database.segmentation()->segment_number( *element_index );
                const auto segment          = _database.segmentation()->segment( segment_number );
                color                       = segment_number == 0 ? QColor { 230, 230, 230, 255 } : segment->color().qcolor();
            }
            else if( _coloring == ColoringMode::eFalseColoring )
            {
                if( const auto colormap = _database.colormap_embedding() )
                {
                    const auto& colors = colormap->colors();
                    color = colors[*element_index].qcolor();
                }
            }
            else if( _coloring == ColoringMode::eSample )
            {
                const auto sample_layout = _database.sample_layout();
                if( const auto sample_index = sample_layout ? sample_layout->sample_index( *element_index ) : -1; sample_index >= 0 )
                {
                    color = sample_layout->sample( static_cast<uint32_t>( sample_index ) ).color.qcolor();
                }
            }

            const auto radius = std::sqrt( _projection_matrix( 0, 0 ) ) * ( projected ? _projected_point_size : _point_size ) + 3.0;

            painter.setPen( QPen { QColor { Qt::black }, 1.0 } );
            painter.setBrush( color );
            painter.drawEllipse( screen, radius, radius );
        }
    }

    if( _coloring == ColoringMode::eSample )
    {
        this->draw_sample_legend( painter, content_rectangle );
    }

    // Render border
    painter.setPen( Qt::black );
    painter.setBrush( Qt::NoBrush );
    painter.drawRect( content_rectangle );

    // Render selection polygon
    if( !_selection_polygon.empty() )
    {
        const auto stroke_color = _selection_mode == InteractionMode::eGrowSegment ? _database.active_segment()->color().qcolor() : QColor { 200, 200, 200 };
        auto brush_color = stroke_color;
        brush_color.setAlpha( 150 );

        painter.setPen( QPen { stroke_color, 2.0 } );
        painter.setBrush( brush_color );
        painter.drawPolygon( _selection_polygon );
    }
}
void EmbeddingViewer::wheelEvent( QWheelEvent* event )
{
    const auto extent = std::min( this->width(), this->height() ) - 20;
    const auto center = this->rect().center();

    const auto normalized = ( event->position() - center ) / ( extent / 2.0 );
    const auto x = ( normalized.x() - _projection_matrix( 0, 3 ) ) / _projection_matrix( 0, 0 );
    const auto y = ( -normalized.y() - _projection_matrix( 1, 3 ) ) / _projection_matrix( 1, 1 );

    constexpr auto sensitivity = 1.1;
    const auto old_scaling = _projection_matrix( 0, 0 );
    const auto new_scaling = old_scaling * ( event->angleDelta().y() >= 0 ? sensitivity : 1.0 / sensitivity );

    _projection_matrix( 0, 0 ) = new_scaling;                        // scale x
    _projection_matrix( 0, 3 ) = normalized.x() - new_scaling * x;   // translate x
    _projection_matrix( 1, 1 ) = new_scaling;                        // scale y
    _projection_matrix( 1, 3 ) = -normalized.y() - new_scaling * y;  // translate y
    _scatterplot_image_valid = false;
    this->update();
}

void EmbeddingViewer::mousePressEvent( QMouseEvent* event )
{
    if( event->button() == Qt::LeftButton )
    {
        _selection_polygon.append( event->position() );
        _selection_mode = InteractionMode::eGrowSegment;
    }
    else if( event->button() == Qt::RightButton )
    {
        _selection_polygon.append( event->position() );
        _selection_mode = InteractionMode::eShrinkSegment;
    }
}
void EmbeddingViewer::mouseReleaseEvent( QMouseEvent* event )
{
    if( event->button() == Qt::LeftButton || event->button() == Qt::RightButton )
    {
        if( _selection_polygon.size() == 1 )
        {
            if( event->button() == Qt::RightButton )
            {
                auto context_menu = QMenu {};

                _database.populate_segmentation_menu( context_menu, true );
                context_menu.addSeparator();

                this->populate_embedding_menu( context_menu );

                auto coloring_menu = context_menu.addMenu( "Coloring" );
                auto coloring_action_group = new QActionGroup { coloring_menu };
                coloring_action_group->setExclusive( true );

                auto coloring_options = std::vector<std::pair<const char*, ColoringMode>> {
                    { "Segmentation", ColoringMode::eSegmentation },
                    { "False-coloring", ColoringMode::eFalseColoring }
                };
                if( const auto sample_layout = _database.sample_layout(); sample_layout && sample_layout->sample_count() > 1 )
                {
                    coloring_options.push_back( { "Sample", ColoringMode::eSample } );
                }

                for( const auto [label, coloring] : coloring_options )
                {
                    const auto action = coloring_menu->addAction( label, [this, coloring]
                    {
                        _coloring = coloring;
                        this->update_coloring();
                    } );

                    action->setCheckable( true );
                    action->setChecked( _coloring == coloring );
                    coloring_action_group->addAction( action );
                }

                auto point_size_menu = context_menu.addMenu( "Point Size" );
                auto point_size_action_group = new QActionGroup { point_size_menu };
                point_size_action_group->setExclusive( true );

                const auto size_options = std::vector<std::pair<const char*, GLfloat>> {
                    { "Very Large", 4.0f },
                    { "Large", 2.0f },
                    { "Medium", 1.0f },
                    { "Small", 0.5f },
                    { "Very Small", 0.2f },
                    { "Extremely Small", 0.1f },
                    { "Microscopic", 0.05f },
                    { "Atomic", 0.02f },
                    { "Subatomic", 0.01f },
                };

                for( const auto [label, size] : size_options )
                {
                    const auto action = point_size_menu->addAction( label, [this, size]
                    {
                        _point_size = size;
                        _scatterplot_image_valid = false;
                        this->update();
                    } );

                    action->setCheckable( true );
                    action->setChecked( _point_size == size );
                    point_size_action_group->addAction( action );
                }

                // Projected embeddings: training and projected points as layers
                if( const auto embedding = _database.embedding(); embedding && embedding->has_projection() )
                {
                    auto layers_menu = context_menu.addMenu( "Projected Points" );

                    const auto add_toggle = [this, layers_menu] ( const char* label, bool& value )
                    {
                        auto action = layers_menu->addAction( label, [this, &value] ( bool checked )
                        {
                            value = checked;
                            this->update_points();
                        } );
                        action->setCheckable( true );
                        action->setChecked( value );
                    };
                    add_toggle( "Show Training Points", _show_training );
                    add_toggle( "Show Projected Points", _show_projected );
                    add_toggle( "Grey Out Training Points", _grey_training );

                    auto projected_size_menu = layers_menu->addMenu( "Projected Point Size" );
                    auto projected_size_group = new QActionGroup { projected_size_menu };
                    projected_size_group->setExclusive( true );
                    for( const auto [label, size] : size_options )
                    {
                        const auto action = projected_size_menu->addAction( label, [this, size]
                        {
                            _projected_point_size = size;
                            _scatterplot_image_valid = false;
                            this->update();
                        } );
                        action->setCheckable( true );
                        action->setChecked( _projected_point_size == size );
                        projected_size_group->addAction( action );
                    }
                }

                context_menu.addAction( "Reset View", [this] { this->reset_projection_matrix(); } );

                auto screenshot_menu = context_menu.addMenu( "Screenshot" );
                screenshot_menu->addAction( "1x Resolution", [this] { this->create_screenshot( 1 ); } );
                screenshot_menu->addAction( "2x Resolution", [this] { this->create_screenshot( 2 ); } );
                screenshot_menu->addAction( "4x Resolution", [this] { this->create_screenshot( 4 ); } );
                screenshot_menu->addAction( "Clipboard", [this] { this->create_screenshot( 0 ); } );

                context_menu.exec( event->globalPosition().toPoint() );
            }
        }
        else if( _selection_mode == InteractionMode::eGrowSegment || _selection_mode == InteractionMode::eShrinkSegment )
        {
            auto selection_polygon = Array<vec2<float>>::allocate( _selection_polygon.size() );
            for( qsizetype i = 0; i < _selection_polygon.size(); ++i )
            {
                const auto world = this->screen_to_world( _selection_polygon[i] );
                selection_polygon[i] = vec2<float> { static_cast<float>( world.x() ), static_cast<float>( world.y() ) };
            }

            const auto segment_number = _selection_mode == InteractionMode::eGrowSegment ? _database.active_segment()->number() : 0;
            const auto segmentation_numbers = _renderer->update_segmentation( _projection_matrix, selection_polygon, segment_number );

            // Several samples: points of hidden samples keep their segment
            const auto visible_elements = SampleLayout::visible_elements( _database.sample_layout().get(), _database.segmentation()->element_count() );
            auto editor = _database.segmentation()->editor();
            for( uint32_t element_index = 0; element_index < segmentation_numbers.size(); ++element_index )
            {
                if( visible_elements.contains( element_index ) )
                {
                    editor.update_value( element_index, segmentation_numbers[element_index] );
                }
            }
        }

        _selection_polygon.clear();
        _selection_mode = InteractionMode::eNone;
    }

    this->update();
}

void EmbeddingViewer::mouseMoveEvent( QMouseEvent* event )
{
    if( event->buttons() & ( Qt::LeftButton | Qt::RightButton ) )
    {
        if( _selection_mode == InteractionMode::eGrowSegment || _selection_mode == InteractionMode::eShrinkSegment )
        {
            _selection_polygon.append( event->position() );
            this->update();
        }
    }

    // Only drawn points (visible samples, shown layers) can be hovered
    if( _search_tree )
    {
        const auto world = this->screen_to_world( event->position() );
        const auto nearest_neighbor_index = _search_tree->nearest_neighbor( vec2<float> { static_cast<float>( world.x() ), static_cast<float>( world.y() ) } );
        if( nearest_neighbor_index < _drawn_positions.size() )
        {
            const auto nearest_neighbor_world = _drawn_positions[nearest_neighbor_index];
            const auto nearest_neighbor_screen = this->world_to_screen( QPointF { nearest_neighbor_world.x, nearest_neighbor_world.y } );
            const auto point_size = nearest_neighbor_index < _training_count ? _point_size : _projected_point_size;

            if( QLineF { event->position(), nearest_neighbor_screen }.length() <= std::sqrt( _projection_matrix( 0, 0 ) ) * point_size + 5.0 )
            {
                _database.update_highlighted_element_index( _drawn_elements[nearest_neighbor_index] );
            }
            else
            {
                _database.update_highlighted_element_index( std::nullopt );
            }
        }
    }

    _cursor_position = event->position();
    this->update();
}
void EmbeddingViewer::leaveEvent( QEvent* event )
{
    _database.update_highlighted_element_index( std::nullopt );
    _cursor_position = QPointF { -1.0, -1.0 };
}

double EmbeddingViewer::world_to_screen_x( double value ) const
{
    const auto extent = std::min( this->width(), this->height() ) - 20;
    const auto center = this->rect().center();
    return center.x() + ( extent / 2.0 ) * ( value * _projection_matrix( 0, 0 ) + _projection_matrix( 0, 3 ) );
}
double EmbeddingViewer::world_to_screen_y( double value ) const
{
    const auto extent = std::min( this->width(), this->height() ) - 20;
    const auto center = this->rect().center();
    return center.y() + ( extent / 2.0 ) * -( value * _projection_matrix( 1, 1 ) + _projection_matrix( 1, 3 ) );
}
QPointF EmbeddingViewer::world_to_screen( const QPointF& world ) const
{
    return QPointF { this->world_to_screen_x( world.x() ), this->world_to_screen_y( world.y() ) };
}

double EmbeddingViewer::screen_to_world_x( double value ) const
{
    const auto extent = std::min( this->width(), this->height() ) - 20;
    const auto center = this->rect().center();
    return ( ( value - center.x() ) / ( extent / 2.0 ) - _projection_matrix( 0, 3 ) ) / _projection_matrix( 0, 0 );
}
double EmbeddingViewer::screen_to_world_y( double value ) const
{
    const auto extent = std::min( this->width(), this->height() ) - 20;
    const auto center = this->rect().center();
    return ( -( value - center.y() ) / ( extent / 2.0 ) - _projection_matrix( 1, 3 ) ) / _projection_matrix( 1, 1 );
}
QPointF EmbeddingViewer::screen_to_world( const QPointF& screen ) const
{
    return QPointF { this->screen_to_world_x( screen.x() ), this->screen_to_world_y( screen.y() ) };
}

void EmbeddingViewer::update_coloring()
{
    // The segment numbers are uploaded in every colouring: the lasso writes into them, and stale
    // numbers would undo segment changes made elsewhere
    const auto segmentation = _database.segmentation();
    auto segment_colors = Array<vec4<float>>::allocate( segmentation->segment_count() );
    segment_colors[0] = vec4<float> { 0.9f, 0.9f, 0.9f, 1.0f };
    for( uint32_t segment_number = 1; segment_number < segmentation->segment_count(); ++segment_number )
    {
        segment_colors[segment_number] = segmentation->segment( segment_number )->color();
    }
    _renderer->update_segmentation( segmentation->segment_numbers(), std::move( segment_colors ) );

    if( _coloring == ColoringMode::eFalseColoring || _coloring == ColoringMode::eSample )
    {
        // One colour per drawn point
        auto point_colors = Array<vec4<float>> { _drawn_elements.size(), vec4<float> { 1.0f, 1.0f, 1.0f, 1.0f } };
        if( _coloring == ColoringMode::eFalseColoring )
        {
            if( const auto colormap = _database.colormap_embedding() )
            {
                const auto& colors = colormap->colors();
                for( size_t i = 0; i < point_colors.size(); ++i )
                {
                    if( _drawn_elements[i] < colors.size() )
                    {
                        const auto color = colors[_drawn_elements[i]];
                        point_colors[i] = vec4<float> { color.x, color.y, color.z, 1.0f };
                    }
                }
            }
        }
        else if( const auto sample_layout = _database.sample_layout() )
        {
            for( size_t i = 0; i < point_colors.size(); ++i )
            {
                if( _drawn_elements[i] < sample_layout->element_count() )
                {
                    if( const auto sample_index = sample_layout->sample_index( _drawn_elements[i] ); sample_index >= 0 )
                    {
                        const auto color = sample_layout->sample( static_cast<uint32_t>( sample_index ) ).color;
                        point_colors[i] = vec4<float> { color.x, color.y, color.z, 1.0f };
                    }
                }
            }
        }
        _renderer->update_point_colors( std::move( point_colors ) );
    }

    _scatterplot_image_valid = false;
    this->update();
}
void EmbeddingViewer::reset_projection_matrix()
{
    _projection_matrix = QMatrix4x4 {};
    _projection_matrix( 0, 0 ) = 0.95f;
    _projection_matrix( 1, 1 ) = 0.95f;
    _scatterplot_image_valid = false;
    this->update();
}
void EmbeddingViewer::import_embedding( const std::filesystem::path& filepath )
{
    if( filepath.empty() )
    {
        return;
    }

    auto error = QString {};
    if( const auto embedding = Embedding::load( filepath, error ) )
    {
        if( embedding->indices().back() >= _database.segmentation()->element_count() )
        {
            QMessageBox::critical( this, "Import Embedding...", "The embedding does not fit this dataset: it refers to pixels the dataset does not have." );
            return;
        }
        _database.update_embedding( embedding );
    }
    else
    {
        Console::error( "Failed to import embedding: " + error.toStdString() );
        QMessageBox::critical( this, "Import Embedding...", error );
    }
}
void EmbeddingViewer::create_screenshot( uint32_t scaling ) const
{
    const auto filepath = scaling == 0 ? QString { "clipboard" } : QFileDialog::getSaveFileName( nullptr, "Export Image...", "", "*.png", nullptr );

    if( !filepath.isEmpty() )
    {
        scaling = std::max( scaling, 1u );

        _renderer->update_texture_size( static_cast<int>( scaling * EmbeddingRenderer::default_texture_size ) );
        const auto extent = std::min( this->width(), this->height() ) - 20;
        const auto image = this->render_points( static_cast<double>( extent ), static_cast<uint32_t>( _renderer->texture_size() ) );
        _renderer->update_texture_size( EmbeddingRenderer::default_texture_size );

        if( filepath == "clipboard" )
        {
            // Workaround for copying and image with transparency into the clipboard
            // https://stackoverflow.com/questions/1260253/how-do-i-put-an-qimage-with-transparency-onto-the-clipboard-for-another-applicat
            auto mime_data = new QMimeData();
            auto image_data = QByteArray {};
            auto image_buffer = QBuffer { &image_data };

            image_buffer.open( QIODevice::WriteOnly );
            image.save( &image_buffer, "PNG" );
            image_buffer.close();
            mime_data->setData( "PNG", image_data );

            QApplication::clipboard()->setMimeData( mime_data );
        }
        else
        {
            image.save( filepath );
        }
    }
}

// ----- EmbeddingViewer: projected embeddings (plan Phase 4) ----- //

namespace
{
    // Wait cursor while a long computation blocks the window
    class WaitCursor
    {
    public:
        WaitCursor()
        {
            QApplication::setOverrideCursor( Qt::WaitCursor );
        }
        ~WaitCursor()
        {
            QApplication::restoreOverrideCursor();
        }
        WaitCursor( const WaitCursor& ) = delete;
        WaitCursor& operator=( const WaitCursor& ) = delete;
    };

    // A view of the values for Python (an empty array if there are none: a memoryview needs data)
    template<class Type> py::object vector_memoryview( const std::vector<Type>& values )
    {
        if( values.empty() )
        {
            return py::module_::import( "numpy" ).attr( "empty" )( 0, py::dtype::of<Type>() );
        }
        return py::memoryview::from_buffer( values.data(), { values.size() }, { sizeof( Type ) } );
    }

    // Model, inputs and sample arguments for the module's functions; std::nullopt after showing
    // why not
    struct PipelineCall
    {
        py::object model;
        py::list inputs;
        py::dict arguments;
    };
    std::optional<PipelineCall> prepare_call( QWidget* parent, const QString& title, const Embedding& embedding, const Database& database )
    {
        const auto databases = EmbeddingCreator::database_registry;
        if( !databases )
        {
            return std::nullopt;
        }
        auto error = QString {};
        const auto model = embedding.model();
        const auto blocks = embedding_pipeline::resolve( model, *databases, error );
        const auto inputs = blocks ? embedding_pipeline::inputs( *blocks, error ) : std::nullopt;
        if( !inputs )
        {
            QMessageBox::critical( parent, title, error );
            return std::nullopt;
        }
        const auto element_count = database.segmentation()->element_count();
        return PipelineCall { model, *inputs, embedding_pipeline::sample_arguments( database.sample_layout().get(), element_count ) };
    }
}

void EmbeddingViewer::update_points()
{
    _search_tree.reset();
    _drawn_positions.clear();
    _drawn_elements.clear();
    _training_count = 0;

    if( const auto embedding = _database.embedding() )
    {
        const auto element_count = _database.segmentation()->element_count();
        const auto visible_elements = SampleLayout::visible_elements( _database.sample_layout().get(), element_count );
        const auto& indices = embedding->indices();
        const auto& coordinates = embedding->coordinates();
        const auto& layers = embedding->layers();

        _drawn_positions.reserve( indices.size() );
        _drawn_elements.reserve( indices.size() );
        for( const auto layer : { Embedding::eTraining, Embedding::eProjected } )
        {
            if( layer == Embedding::eTraining ? _show_training : _show_projected )
            {
                for( size_t i = 0; i < indices.size(); ++i )
                {
                    if( layers[i] == layer && indices[i] < element_count && visible_elements.contains( indices[i] ) )
                    {
                        _drawn_positions.push_back( coordinates[i] );
                        _drawn_elements.push_back( indices[i] );
                    }
                }
            }
            if( layer == Embedding::eTraining )
            {
                _training_count = static_cast<uint32_t>( _drawn_positions.size() );
            }
        }
    }

    _renderer->update_points( _drawn_positions, _drawn_elements );
    if( !_drawn_positions.empty() )
    {
        _search_tree.reset( new Embedding::SearchTree { _drawn_positions } );
    }
    this->update_coloring();
}

GLfloat EmbeddingViewer::adjusted_point_size( GLfloat point_size, double extent, uint32_t texture_size ) const
{
    return static_cast<GLfloat>( ( point_size * std::sqrt( _projection_matrix( 0, 0 ) ) ) / 72.0 * QGuiApplication::primaryScreen()->physicalDotsPerInch() / ( extent / texture_size ) );
}

QImage EmbeddingViewer::render_points( double extent, uint32_t texture_size ) const
{
    const auto colors = _coloring == ColoringMode::eSegmentation ? EmbeddingRenderer::PointColors::eSegments : EmbeddingRenderer::PointColors::ePerPoint;
    const auto count = static_cast<uint32_t>( _drawn_positions.size() );
    const auto projected_count = count - _training_count;

    // Training points first; projected points on top of them
    auto image = QImage {};
    if( _training_count > 0 )
    {
        const auto grey = _grey_training && projected_count > 0;
        image = _renderer->render( _projection_matrix, this->adjusted_point_size( _point_size, extent, texture_size ),
            grey ? EmbeddingRenderer::PointColors::eUniform : colors, 0, _training_count, vec4<float> { 0.7f, 0.7f, 0.7f, 1.0f } );
    }
    if( projected_count > 0 )
    {
        auto projected = _renderer->render( _projection_matrix, this->adjusted_point_size( _projected_point_size, extent, texture_size ), colors, _training_count, projected_count );
        if( image.isNull() )
        {
            image = std::move( projected );
        }
        else if( !projected.isNull() )
        {
            image = image.convertToFormat( QImage::Format_ARGB32_Premultiplied );
            auto painter = QPainter { &image };
            painter.drawImage( 0, 0, projected );
        }
    }
    return image;
}

bool EmbeddingViewer::is_drawn( uint32_t element_index ) const
{
    const auto embedding = _database.embedding();
    const auto point_index = embedding ? embedding->point_index( element_index ) : std::nullopt;
    if( !point_index )
    {
        return false;
    }
    if( embedding->layers()[*point_index] == Embedding::eProjected ? !_show_projected : !_show_training )
    {
        return false;
    }
    const auto sample_layout = _database.sample_layout();
    return !sample_layout || sample_layout->sample_count() == 0 || element_index >= sample_layout->element_count() || sample_layout->is_visible_element( element_index );
}

void EmbeddingViewer::draw_sample_legend( QPainter& painter, const QRect& content_rectangle ) const
{
    const auto sample_layout = _database.sample_layout();
    if( !sample_layout )
    {
        return;
    }

    const auto metrics = painter.fontMetrics();
    auto position = QPointF { content_rectangle.left() + 8.0, content_rectangle.top() + 8.0 + metrics.ascent() };
    for( const auto& sample : sample_layout->samples() )
    {
        if( !sample.visible )
        {
            continue;
        }
        painter.setPen( Qt::NoPen );
        painter.setBrush( sample.color.qcolor() );
        painter.drawEllipse( QPointF { position.x() + 4.0, position.y() - metrics.ascent() / 2.0 + 1.0 }, 4.0, 4.0 );
        painter.setPen( Qt::black );
        painter.drawText( QPointF { position.x() + 14.0, position.y() }, sample.name );
        position.ry() += metrics.height();
    }
}

void EmbeddingViewer::populate_embedding_menu( QMenu& menu )
{
    auto embedding_menu = menu.addMenu( "Embedding" );

    embedding_menu->addAction( "Create", [this]
    {
        auto embedding_creator = EmbeddingCreator {};
        if( embedding_creator.exec() == QDialog::Accepted )
        {
            if( const auto embedding = embedding_creator.embedding() )
            {
                _database.update_embedding( embedding );
            }
            else
            {
                this->import_embedding( embedding_creator.filepath() );
            }
        }
    } );
    embedding_menu->addAction( "Import", [this]
    {
        auto selected_filter = QString { "*.mia" };
        const auto filepath = QFileDialog::getOpenFileName( this, "Import Embedding...", "", "*.csv;;*.mia", &selected_filter );
        this->import_embedding( std::filesystem::path { filepath.toStdWString() } );
    } );

    const auto embedding = _database.embedding();
    auto export_action = embedding_menu->addAction( "Export...", this, &EmbeddingViewer::export_embedding );
    export_action->setEnabled( static_cast<bool>( embedding ) );
    auto settings_action = embedding_menu->addAction( "Settings...", this, &EmbeddingViewer::show_description );
    settings_action->setEnabled( static_cast<bool>( embedding ) );

    // Placing samples into the embedding needs a model that can do it
    auto can_project = false;
    if( embedding )
    {
        auto interpreter = py::interpreter {};
        try
        {
            can_project = embedding_pipeline::can_project( embedding->model() );
        }
        catch( const py::error_already_set& error )
        {
            Console::warning( std::format( "Embedding model check failed: {}", error.what() ) );
        }
    }
    embedding_menu->addSeparator();
    auto project_action = embedding_menu->addAction( "Project Samples...", this, &EmbeddingViewer::project_samples );
    project_action->setEnabled( can_project );
    auto transfer_action = embedding_menu->addAction( "Transfer Segments to Projected Pixels...", this, &EmbeddingViewer::transfer_segments );
    transfer_action->setEnabled( can_project && embedding->has_projection() );
    auto ood_action = embedding_menu->addAction( "Out-of-Distribution Score", this, &EmbeddingViewer::create_ood_feature );
    ood_action->setEnabled( can_project && embedding->has_projection() );
    if( embedding && !can_project )
    {
        project_action->setToolTip( "Needs an embedding made by this version of MIA with PCA or UMAP, with its model" );
        embedding_menu->setToolTipsVisible( true );
    }

    if( _database.dataset()->spatial_metadata() )
    {
        embedding_menu->addSeparator();
        embedding_menu->addAction( "Channels (experimental)", this, &EmbeddingViewer::request_channels_embedding );
    }
}

void EmbeddingViewer::export_embedding()
{
    const auto embedding = _database.embedding();
    if( !embedding )
    {
        return;
    }

    auto selected_filter = QString { "*.mia" };
    const auto filepath = QFileDialog::getSaveFileName( this, "Export Embedding...", "", "*.mia;;*.csv", &selected_filter );
    if( filepath.isEmpty() )
    {
        return;
    }

    auto include_model = false;
    if( filepath.endsWith( ".mia", Qt::CaseInsensitive ) && !embedding->model().is_none() )
    {
        include_model = QMessageBox::question( this, "Export Embedding...",
            "Include the model? It is needed to place samples into the embedding later. A UMAP model can be large." ) == QMessageBox::Yes;
    }

    auto interpreter = py::interpreter {};
    if( const auto error = embedding->save( std::filesystem::path { filepath.toStdWString() }, include_model ) )
    {
        QMessageBox::critical( this, "Export Embedding...", *error );
    }
}

void EmbeddingViewer::show_description()
{
    const auto embedding = _database.embedding();
    if( !embedding )
    {
        return;
    }

    auto text = embedding->description();
    if( text.isEmpty() )
    {
        auto interpreter = py::interpreter {};
        try
        {
            if( embedding_pipeline::is_pipeline( embedding->model() ) )
            {
                text = embedding_pipeline::describe( embedding->model() );
            }
        }
        catch( const py::error_already_set& error )
        {
            Console::warning( std::format( "Embedding description failed: {}", error.what() ) );
        }
    }
    if( text.isEmpty() )
    {
        text = "No settings were recorded for this embedding (made by an older MIA, or imported from a CSV file).";
    }

    auto dialog = QDialog { this };
    dialog.setWindowTitle( "Embedding Settings" );
    dialog.resize( 520, 600 );
    auto text_edit = new QPlainTextEdit { text };
    text_edit->setReadOnly( true );
    text_edit->setFont( QFontDatabase::systemFont( QFontDatabase::FixedFont ) );
    auto close = new QPushButton { "Close" };
    auto layout = new QVBoxLayout { &dialog };
    layout->addWidget( text_edit, 1 );
    layout->addWidget( close );
    QObject::connect( close, &QPushButton::clicked, &dialog, &QDialog::accept );
    dialog.exec();
}

void EmbeddingViewer::project_samples()
{
    const auto embedding = _database.embedding();
    if( !embedding )
    {
        return;
    }

    const auto segmentation = _database.segmentation();
    const auto sample_layout = _database.sample_layout();
    const auto has_samples = sample_layout && sample_layout->sample_count() > 0 && sample_layout->element_count() == segmentation->element_count();

    // Preselected are the samples without points in the embedding yet
    auto present = std::vector<uint8_t>( has_samples ? sample_layout->sample_count() : 0, 0 );
    for( const auto element_index : embedding->indices() )
    {
        if( has_samples && element_index < sample_layout->element_count() )
        {
            if( const auto sample_index = sample_layout->sample_index( element_index ); sample_index >= 0 )
            {
                present[static_cast<size_t>( sample_index )] = 1;
            }
        }
    }

    auto dialog = QDialog { this };
    dialog.setWindowTitle( "Project Samples..." );
    auto samples_list = new QListWidget {};
    samples_list->setSelectionMode( QAbstractItemView::NoSelection );
    for( uint32_t sample_index = 0; has_samples && sample_index < sample_layout->sample_count(); ++sample_index )
    {
        const auto& sample = sample_layout->sample( sample_index );
        auto item = new QListWidgetItem { sample.name + ( present[sample_index] ? " (has points)" : "" ) };
        item->setFlags( item->flags() | Qt::ItemIsUserCheckable );
        item->setCheckState( present[sample_index] ? Qt::Unchecked : Qt::Checked );
        samples_list->addItem( item );
    }
    auto segment_selector = new SegmentSelector { segmentation };
    auto button = new QPushButton { "Project" };
    auto form = new QFormLayout { &dialog };
    form->addRow( "Samples", samples_list );
    form->setRowVisible( samples_list, has_samples );
    form->addRow( "Filter", segment_selector );
    form->addRow( new QLabel { "Pixels already in the embedding are left out." } );
    form->addRow( button );
    QObject::connect( button, &QPushButton::clicked, &dialog, &QDialog::accept );
    if( dialog.exec() != QDialog::Accepted )
    {
        return;
    }

    auto samples = std::vector<uint32_t> {};
    for( int row = 0; row < samples_list->count(); ++row )
    {
        if( samples_list->item( row )->checkState() == Qt::Checked )
        {
            samples.push_back( static_cast<uint32_t>( row ) );
        }
    }
    if( has_samples && samples.empty() )
    {
        return;
    }
    const auto selected_segment = segment_selector->selected_segment();
    const auto segment_number = selected_segment ? static_cast<int32_t>( selected_segment->number() ) : -1;

    auto interpreter = py::interpreter {};
    const auto wait_cursor = WaitCursor {};
    auto summary = QString {};
    try
    {
        auto module = embedding_pipeline::module();
        const auto call = prepare_call( this, "Project Samples...", *embedding, _database );
        if( !call )
        {
            return;
        }

        const auto element_samples = call->arguments.contains( "element_samples" ) ? py::object { call->arguments["element_samples"] } : py::object { py::none {} };
        const auto segmentation_memoryview = py::memoryview::from_buffer( segmentation->segment_numbers().data(), { segmentation->element_count() }, { sizeof( uint32_t ) } );
        const auto selected_rows = module.attr( "select_rows" )( segmentation->element_count(), segmentation_memoryview, segment_number, element_samples,
            has_samples ? py::object { py::cast( samples ) } : py::object { py::none {} } );
        const auto rows = py::module_::import( "numpy" ).attr( "setdiff1d" )( selected_rows, vector_memoryview( embedding->indices() ) );

        const auto result = module.attr( "project" )( call->model, call->inputs, rows, **call->arguments );
        const auto indices_array = result["indices"].cast<py::array_t<uint32_t, py::array::c_style | py::array::forcecast>>();
        const auto coordinates_array = result["coordinates"].cast<py::array_t<float, py::array::c_style | py::array::forcecast>>();
        summary = QString::fromStdString( result["summary"].cast<std::string>() );

        const auto added = static_cast<size_t>( indices_array.size() );
        if( added == 0 )
        {
            QMessageBox::information( this, "Project Samples...", "No pixels were placed into the embedding.\n\n" + summary );
            return;
        }

        // The embedding with the new points as projected points
        auto indices = embedding->indices();
        auto coordinates = embedding->coordinates();
        auto layers = embedding->layers();
        indices.insert( indices.end(), indices_array.data(), indices_array.data() + added );
        const auto points = reinterpret_cast<const vec2<float>*>( coordinates_array.data() );
        coordinates.insert( coordinates.end(), points, points + added );
        layers.insert( layers.end(), added, static_cast<uint8_t>( Embedding::eProjected ) );

        auto projected = QSharedPointer<Embedding>::create( std::move( indices ), std::move( coordinates ), std::move( layers ) );
        projected->update_model( call->model );     // now with the new samples' statistics
        projected->update_description( embedding_pipeline::describe( call->model ) );
        _database.update_embedding( projected );
    }
    catch( const py::error_already_set& error )
    {
        Console::error( std::format( "Python error while projecting samples: {}", error.what() ) );
        QMessageBox::critical( this, "Project Samples...", "The samples could not be projected.\n\n" + embedding_pipeline::error_message( error ) );
        return;
    }
    catch( const std::exception& exception )
    {
        QMessageBox::critical( this, "Project Samples...", "The samples could not be projected.\n\n" + QString::fromStdString( exception.what() ) );
        return;
    }

    Console::info( summary.toStdString() );
}

void EmbeddingViewer::transfer_segments()
{
    const auto embedding = _database.embedding();
    if( !embedding || !embedding->has_projection() )
    {
        return;
    }

    auto dialog = QDialog { this };
    dialog.setWindowTitle( "Transfer Segments..." );
    auto neighbours = new QSpinBox {};
    neighbours->setRange( 1, 200 );
    neighbours->setValue( 15 );
    neighbours->setToolTip( "Each projected pixel gets the most common segment of this many nearest training pixels" );
    auto apply_to = new QComboBox {};
    apply_to->addItem( "Unassigned Projected Pixels", 0 );
    apply_to->addItem( "All Projected Pixels", 1 );
    apply_to->addItem( "None (Fractions Only)", 2 );
    auto button = new QPushButton { "Transfer" };
    auto form = new QFormLayout { &dialog };
    form->addRow( "Neighbours", neighbours );
    form->addRow( "Apply to", apply_to );
    form->addRow( new QLabel { "Unassigned training pixels count as a segment of their own.\nPixels of hidden samples are not changed." } );
    form->addRow( button );
    QObject::connect( button, &QPushButton::clicked, &dialog, &QDialog::accept );
    if( dialog.exec() != QDialog::Accepted )
    {
        return;
    }

    const auto segmentation = _database.segmentation();
    const auto sample_layout = _database.sample_layout();
    const auto& indices = embedding->indices();
    const auto& layers = embedding->layers();

    auto training_rows = std::vector<uint32_t> {};
    auto training_labels = std::vector<uint32_t> {};
    auto query_rows = std::vector<uint32_t> {};
    for( size_t i = 0; i < indices.size(); ++i )
    {
        if( layers[i] == Embedding::eTraining )
        {
            training_rows.push_back( indices[i] );
            training_labels.push_back( segmentation->segment_number( indices[i] ) );
        }
        else
        {
            query_rows.push_back( indices[i] );
        }
    }

    auto interpreter = py::interpreter {};
    const auto wait_cursor = WaitCursor {};
    auto report = QString {};
    auto table = QString { "sample,segment,fraction\n" };
    try
    {
        auto module = embedding_pipeline::module();
        auto call = prepare_call( this, "Transfer Segments...", *embedding, _database );
        if( !call )
        {
            return;
        }

        call->arguments["k"] = neighbours->value();
        const auto result = module.attr( "transfer_labels" )( call->model, call->inputs, vector_memoryview( training_rows ), vector_memoryview( training_labels ),
            vector_memoryview( query_rows ), **call->arguments );
        const auto labels = result["labels"].cast<py::array_t<int64_t, py::array::c_style | py::array::forcecast>>();
        const auto agreement = result["agreement"].cast<py::array_t<float, py::array::c_style | py::array::forcecast>>();

        // Fractions per sample and segment
        const auto segment_name = [&segmentation] ( int64_t label )
        {
            if( label <= 0 || label >= segmentation->segment_count() )
            {
                return QString { "Unassigned" };
            }
            return segmentation->segment( static_cast<uint32_t>( label ) )->identifier();
        };
        const auto fractions = result["fractions"].cast<py::dict>();
        for( const auto [sample_key, sample_fractions] : fractions )
        {
            const auto sample = QString::fromStdString( sample_key.cast<std::string>() );
            report += sample + ":\n";
            for( const auto [label_key, fraction_value] : sample_fractions.cast<py::dict>() )
            {
                const auto label = label_key.cast<int64_t>();
                const auto value = fraction_value.cast<double>();
                report += QString { "    %1: %2 %\n" }.arg( segment_name( label ) ).arg( value * 100.0, 0, 'f', 1 );
                table += QString { "%1,%2,%3\n" }.arg( sample, segment_name( label ) ).arg( value, 0, 'g', 6 );
            }
        }

        // Segments of the projected pixels (visible samples only)
        const auto mode = apply_to->currentData().toInt();
        if( mode != 2 )
        {
            const auto visible_elements = SampleLayout::visible_elements( sample_layout.get(), segmentation->element_count() );
            auto editor = segmentation->editor();
            for( size_t i = 0; i < query_rows.size(); ++i )
            {
                const auto label = labels.at( static_cast<py::ssize_t>( i ) );
                const auto element_index = query_rows[i];
                if( label >= 0 && label < segmentation->segment_count() && visible_elements.contains( element_index ) && ( mode == 1 || segmentation->segment_number( element_index ) == 0 ) )
                {
                    editor.update_value( element_index, static_cast<uint32_t>( label ) );
                }
            }
        }

        // How sure each transfer was, as a feature
        auto values = Array<double> { segmentation->element_count(), std::numeric_limits<double>::quiet_NaN() };
        for( size_t i = 0; i < query_rows.size(); ++i )
        {
            values[query_rows[i]] = agreement.at( static_cast<py::ssize_t>( i ) );
        }
        _database.features()->append( QSharedPointer<ValuesFeature>::create( std::move( values ), "Segment Transfer Agreement" ) );
    }
    catch( const py::error_already_set& error )
    {
        Console::error( std::format( "Python error during segment transfer: {}", error.what() ) );
        QMessageBox::critical( this, "Transfer Segments...", "The segments could not be transferred.\n\n" + embedding_pipeline::error_message( error ) );
        return;
    }

    Console::info( ( "Segment transfer:\n" + report ).toStdString() );
    auto message = QMessageBox { QMessageBox::Information, "Transfer Segments...", "Fraction of projected pixels per segment of their nearest training pixels:\n\n" + report, QMessageBox::Ok, this };
    message.setDetailedText( table );
    message.exec();
}

void EmbeddingViewer::create_ood_feature()
{
    const auto embedding = _database.embedding();
    if( !embedding || !embedding->has_projection() )
    {
        return;
    }

    const auto segmentation = _database.segmentation();
    const auto sample_layout = _database.sample_layout();
    const auto& indices = embedding->indices();
    const auto& layers = embedding->layers();
    auto training_rows = std::vector<uint32_t> {};
    for( size_t i = 0; i < indices.size(); ++i )
    {
        if( layers[i] == Embedding::eTraining )
        {
            training_rows.push_back( indices[i] );
        }
    }

    auto interpreter = py::interpreter {};
    const auto wait_cursor = WaitCursor {};
    auto report = QString {};
    try
    {
        auto module = embedding_pipeline::module();
        const auto call = prepare_call( this, "Out-of-Distribution Score", *embedding, _database );
        if( !call )
        {
            return;
        }

        const auto result = module.attr( "ood_scores" )( call->model, call->inputs, vector_memoryview( indices ), vector_memoryview( training_rows ), **call->arguments );
        const auto scores = result["scores"].cast<py::array_t<float, py::array::c_style | py::array::forcecast>>();
        const auto threshold = result["threshold"].cast<double>();

        auto values = Array<double> { segmentation->element_count(), std::numeric_limits<double>::quiet_NaN() };
        for( size_t i = 0; i < indices.size(); ++i )
        {
            values[indices[i]] = scores.at( static_cast<py::ssize_t>( i ) );
        }

        // Share of each sample's training and projected pixels above the threshold
        auto counts = std::map<std::pair<QString, uint8_t>, std::pair<uint64_t, uint64_t>> {};
        for( size_t i = 0; i < indices.size(); ++i )
        {
            const auto score = scores.at( static_cast<py::ssize_t>( i ) );
            if( std::isnan( score ) )
            {
                continue;
            }
            auto sample = QString { "All" };
            if( sample_layout && indices[i] < sample_layout->element_count() )
            {
                if( const auto sample_index = sample_layout->sample_index( indices[i] ); sample_index >= 0 )
                {
                    sample = sample_layout->sample( static_cast<uint32_t>( sample_index ) ).name;
                }
            }
            auto& count = counts[{ sample, layers[i] }];
            ++count.first;
            count.second += score > threshold ? 1 : 0;
        }
        report = QString { "Threshold (99th percentile of the training pixels): %1\n\n" }.arg( threshold, 0, 'f', 2 );
        for( const auto& [key, count] : counts )
        {
            const auto layer = key.second == Embedding::eProjected ? QString { "projected" } : QString { "training" };
            report += QString { "%1 (%2): %3 % above\n" }.arg( key.first, layer ).arg( 100.0 * static_cast<double>( count.second ) / static_cast<double>( std::max<uint64_t>( count.first, 1 ) ), 0, 'f', 1 );
        }

        _database.features()->append( QSharedPointer<ValuesFeature>::create( std::move( values ), "Out-of-Distribution Score" ) );
    }
    catch( const py::error_already_set& error )
    {
        Console::error( std::format( "Python error during out-of-distribution scores: {}", error.what() ) );
        QMessageBox::critical( this, "Out-of-Distribution Score", "The scores could not be computed.\n\n" + embedding_pipeline::error_message( error ) );
        return;
    }

    Console::info( report.toStdString() );
    QMessageBox::information( this, "Out-of-Distribution Score",
        "Added the feature \"Out-of-Distribution Score\": about 1 means like the training pixels, much more means unlike any of them.\n\n" + report );
}

// ----- EmbeddingViewer::SearchTree ----- //

EmbeddingViewer::SearchTree::SearchTree( const std::vector<vec2<float>>& points ) : _points { points }, _indices( _points.size() )
{
    std::iota( _indices.begin(), _indices.end(), 0 );
    this->construct_partitions_recursive( Partition::Axis::eX, 0, static_cast<uint32_t>( _points.size() ) );
}

const std::vector<vec2<float>>& EmbeddingViewer::SearchTree::points() const noexcept
{
    return _points;
}
uint32_t EmbeddingViewer::SearchTree::nearest_neighbor( vec2<float> point )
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

uint32_t EmbeddingViewer::SearchTree::construct_partitions_recursive( Partition::Axis axis, uint32_t begin, uint32_t end )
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