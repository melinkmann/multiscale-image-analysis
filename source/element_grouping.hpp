#pragma once
#include "utility.hpp"

#include <qcolor.h>
#include <qobject.h>
#include <qrect.h>
#include <qsharedpointer.h>

class QMenu;
class QPainter;
class SampleLayout;
class Segmentation;

// How the plots split pixels into groups (plan section 4.4, phase 3): by segment (as MIA always
// did), by sample, or by sample and segment. Shared by a workspace's spectrum, histogram and
// boxplot viewers, so changing it in one changes all three.
//
// Only visible samples take part; gaps between samples never do. Grouping by segment leaves out
// unassigned pixels (segment 0), grouping by sample includes them. Empty groups are left out.
class ElementGrouping : public QObject
{
    Q_OBJECT
public:
    enum class Mode : uint32_t
    {
        eSegment,
        eSample,
        eSampleSegment
    };
    // With eSampleSegment: which of the two the colour shows; the other is shown by line style
    enum class Colouring : uint32_t
    {
        eSegment,
        eSample
    };

    struct Group
    {
        QString label;
        QColor color;
        Qt::PenStyle style = Qt::SolidLine;
        int32_t segment_number = -1;    // -1: every segment, unassigned pixels included
        int32_t sample_index = -1;      // -1: every visible sample
        uint64_t element_count = 0;
    };

    ElementGrouping( QSharedPointer<const Segmentation> segmentation, QSharedPointer<const SampleLayout> sample_layout = nullptr );

    Mode mode() const noexcept;
    void update_mode( Mode mode );
    // The mode in use: grouping by sample needs more than one sample, otherwise it is by segment
    Mode effective_mode() const;
    Colouring colouring() const noexcept;
    void update_colouring( Colouring colouring );

    void update_sample_layout( QSharedPointer<const SampleLayout> sample_layout );
    // More than one sample, so grouping by sample means something
    bool has_samples() const;

    const std::vector<Group>& groups() const;
    // Group index of every element; -1 for elements in no group
    const Array<int32_t>& element_groups() const;
    // Element indices of every group, in increasing order
    std::vector<std::vector<uint32_t>> group_elements() const;

    // "Group By" submenu for a viewer's context menu
    void populate_menu( QMenu& menu );
    // Legend of the groups in the top-left corner of `area`: line samples (spectra, outlines) or
    // filled boxes. Long lists end with "+ n more".
    void draw_legend( QPainter& painter, const QRectF& area, bool lines ) const;

    // Also used to remember the choice in the settings
    static QString mode_name( Mode mode );
    static std::optional<Mode> mode_from_name( const QString& name );

signals:
    // Groups, their members, labels or colours changed
    void groups_changed() const;

private:
    void invalidate();
    void compute() const;
    void save_settings() const;

    QSharedPointer<const Segmentation> _segmentation;
    QSharedPointer<const SampleLayout> _sample_layout;
    Mode _mode = Mode::eSegment;
    Colouring _colouring = Colouring::eSegment;

    mutable bool _valid = false;
    mutable std::vector<Group> _groups;
    mutable Array<int32_t> _element_groups;
};
