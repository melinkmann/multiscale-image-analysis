#pragma once
#include "dataset.hpp"
#include "grouped_statistics.hpp"

#include <qobject.h>
#include <qsharedpointer.h>

class SampleLayout;

// Statistics of a dataset per segment and sample (plan section 5, phase 2).
//
// Kept up to date while segments are drawn: an edit of the segmentation only touches the elements
// that changed segment (Segmentation::segment_numbers_edited), instead of a pass over the whole
// dataset (with 2E6 pixels and 500 channels, about 4 GB). Everything else (loading a
// segmentation, removing a segment, new intensities, a new sample layout) recomputes everything
// the next time the statistics are needed.
//
// Without a sample layout (or with a single sample), there is one sample covering all elements.
// Canvas gaps between samples belong to no sample and are not counted.
class SegmentStatistics : public QObject
{
    Q_OBJECT
public:
    SegmentStatistics( const Dataset& dataset, QSharedPointer<const Segmentation> segmentation, QSharedPointer<const SampleLayout> sample_layout );

    void update_sample_layout( QSharedPointer<const SampleLayout> sample_layout );

    uint32_t segment_count() const;
    uint32_t sample_count() const;

    // Per segment over the visible samples: what the viewers show
    const Array<Dataset::Statistics>& visible() const;

    // One segment in one sample, regardless of visibility
    Dataset::Statistics statistics( uint32_t segment_number, uint32_t sample_index ) const;
    uint64_t element_count( uint32_t segment_number, uint32_t sample_index ) const;

    // A segment (-1: every segment, unassigned pixels included) in a sample (-1: every visible
    // sample), as ElementGrouping::Group describes its groups
    Dataset::Statistics combined( int32_t segment_number, int32_t sample_index ) const;

signals:
    void changed() const;

private:
    void invalidate();
    void apply_edit( const SegmentationEdit& edit );
    void append_segment();

    // Brings the statistics up to date: a full computation, or only the unknown extremes
    void ensure() const;
    void compute() const;
    void refresh() const;

    // The layout's sample of every element (sample index + 1, 0 for gaps), or nullptr if there is
    // no usable layout and all elements belong to one sample
    const Array<uint16_t>* element_samples() const;

    Dataset::Statistics to_statistics( const GroupedStatistics::Channel* channels ) const;

    const Dataset& _dataset;
    QWeakPointer<const Segmentation> _segmentation;
    QSharedPointer<const SampleLayout> _sample_layout;

    mutable GroupedStatistics _statistics;      // group = segment_number * sample_count + sample
    mutable std::vector<uint64_t> _element_counts;
    mutable uint32_t _sample_count = 1;
    mutable bool _uses_layout = false;
    mutable bool _valid = false;
    mutable std::optional<Array<Dataset::Statistics>> _visible;

    bool _edit_applied = false;     // the next segment_numbers_changed belongs to an applied edit
};
