#pragma once
#include "utility.hpp"

#include <qobject.h>
#include <qsharedpointer.h>

class ElementGrouping;
class Feature;
class SampleLayout;

// ----- Histogram ----- //

class Histogram : public QObject
{
    Q_OBJECT
public:
    Histogram( uint32_t bincount );

    QSharedPointer<const Feature> feature() const;
    void update_feature( QSharedPointer<const Feature> feature );

    uint32_t bincount() const noexcept;
    void update_bincount( uint32_t bincount );

    const Array<double>& edges() const;
    const Array<uint32_t>& counts() const;

    // Projects with several samples: only elements of visible samples are counted
    void update_sample_layout( QSharedPointer<const SampleLayout> sample_layout );

signals:
    void feature_changed( QSharedPointer<const Feature> feature );
    void bincount_changed( uint32_t bincount );
    void edges_changed();
    void counts_changed();

private:
    Array<double> compute_edges() const;
    Array<uint32_t> compute_counts() const;

    QWeakPointer<const Feature> _feature;
    QSharedPointer<const SampleLayout> _sample_layout;
    uint32_t _bincount;

    Computed<Array<double>> _edges;
    Computed<Array<uint32_t>> _counts;
};

// ----- StackedHistogram ----- //

// Counts per group of an ElementGrouping: per segment as before, or per sample, or per segment
// and sample. The grouping decides which pixels take part (visible samples only).
class StackedHistogram : public QObject
{
    Q_OBJECT
public:
    StackedHistogram( uint32_t bincount );

    QSharedPointer<const ElementGrouping> grouping() const;
    void update_grouping( QSharedPointer<const ElementGrouping> grouping );

    QSharedPointer<const Feature> feature() const;
    void update_feature( QSharedPointer<const Feature> feature );

    uint32_t bincount() const noexcept;
    void update_bincount( uint32_t bincount );

    const Array<double>& edges() const;
    // Per group (ElementGrouping::groups()), per bin
    const Array<Array<uint32_t>>& counts() const;

signals:
    void grouping_changed( QSharedPointer<const ElementGrouping> grouping );
    void feature_changed( QSharedPointer<const Feature> feature );
    void bincount_changed( uint32_t bincount );
    void edges_changed();
    void counts_changed();

private:
    Array<double> compute_edges() const;
    Array<Array<uint32_t>> compute_counts() const;

    QSharedPointer<const ElementGrouping> _grouping;
    QWeakPointer<const Feature> _feature;
    uint32_t _bincount;

    Computed<Array<double>> _edges;
    Computed<Array<Array<uint32_t>>> _counts;
};