#pragma once
#include <qdialog.h>
#include <qsharedpointer.h>
#include <qtransform.h>

class Colormap1D;
class Dataset;
class DatasetChannelsFeature;

class DatasetAlignmentDialog : public QDialog
{
    Q_OBJECT
public:
    enum class InteractionMode
    {
        eNone,
        eMovePoint
    };

    enum class InterpolationMode
    {
        eNearestNeighbor,
        eBilinear
    };

    enum class EdgeMode
    {
        eZero,
        eClamp
    };

    DatasetAlignmentDialog( QSharedPointer<Dataset> source, QSharedPointer<Dataset> target );

    QSharedPointer<Dataset> source() const noexcept;
    QSharedPointer<Dataset> target() const noexcept;
    QSharedPointer<Dataset> aligned() const noexcept;

    // The alignment as an affine map from source to target pixel coordinates, with pixel corners
    // at whole numbers (pixel (i, j) covers [i, i + 1) x [j, j + 1)).
    QTransform pixel_transform() const;
    void update_pixel_transform( const QTransform& transform );

    InterpolationMode interpolation_mode() const noexcept;
    void update_interpolation_mode( InterpolationMode interpolation_mode );

    // If false, "Confirm Alignment" only accepts the dialog and aligned() stays empty; the caller
    // resamples using pixel_transform(). Default true.
    void update_compute_aligned( bool compute_aligned );

    void paintEvent( QPaintEvent* event ) override;

    void mousePressEvent( QMouseEvent* event ) override;
    void mouseMoveEvent( QMouseEvent* event ) override;
    void mouseReleaseEvent( QMouseEvent* event ) override;

    void wheelEvent( QWheelEvent* event ) override;

private:
    QRectF source_rectangle() const;
    QRectF target_rectangle() const;

    QSharedPointer<Dataset> _source;
    QSharedPointer<Dataset> _target;
    QSharedPointer<Dataset> _aligned;

    QSharedPointer<DatasetChannelsFeature> _source_feature;
    QSharedPointer<DatasetChannelsFeature> _target_feature;

    QSharedPointer<Colormap1D> _source_colormap;
    QSharedPointer<Colormap1D> _target_colormap;

    InteractionMode _interaction_mode           = InteractionMode::eNone;
    std::optional<size_t> _active_point_index   = std::nullopt;

    InterpolationMode _interpolation_mode   = InterpolationMode::eBilinear;
    EdgeMode _edge_mode                     = EdgeMode::eZero;

    qreal _source_opacity = 0.5;

    std::array<QPointF, 3> _source_points {
        QPointF { 0.0, 0.0 }, QPointF { 1.0, 0.0 }, QPointF { 0.0, 1.0 }
    };
    std::array<QPointF, 3> _target_points {
        QPointF { 0.0, 0.0 }, QPointF { 1.0, 0.0 }, QPointF { 0.0, 1.0 }
    };

    QTransform _transform;
    bool _compute_aligned = true;
};