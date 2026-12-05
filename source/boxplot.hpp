#pragma once
#include "utility.hpp"

#include <qobject.h>
#include <qsharedpointer.h>

class ElementGrouping;
class Feature;
class SampleLayout;

// ----- GroupedBoxplot ----- //

// Box statistics of a feature per group of an ElementGrouping (segments, samples, or segments per
// sample), and of all pixels of the visible samples.
class GroupedBoxplot : public QObject
{
    Q_OBJECT
public:
    struct Statistics
    {
        double minimum = 0.0;
        double maximum = 0.0;
        double average = 0.0;
        double standard_deviation = 0.0;
        double lower_quartile = 0.0;
        double upper_quartile = 0.0;
        double median = 0.0;
        uint64_t count = 0;     // pixels with a value
    };

    GroupedBoxplot();

    QSharedPointer<const ElementGrouping> grouping() const;
    void update_grouping( QSharedPointer<const ElementGrouping> grouping );

    QSharedPointer<const Feature> feature() const;
    void update_feature( QSharedPointer<const Feature> feature );

    // Projects with several samples: the box of all pixels only counts visible samples
    void update_sample_layout( QSharedPointer<const SampleLayout> sample_layout );

    // Per group (ElementGrouping::groups())
    const Array<Statistics>& statistics() const;
    // All pixels of the visible samples
    const Statistics& overall() const;

signals:
    void grouping_changed( QSharedPointer<const ElementGrouping> grouping );
    void feature_changed( QSharedPointer<const Feature> feature );
    void statistics_changed();

private:
    struct Result
    {
        Statistics overall;
        Array<Statistics> groups;
    };
    Result compute_statistics() const;

    QSharedPointer<const ElementGrouping> _grouping;
    QWeakPointer<const Feature> _feature;
    QSharedPointer<const SampleLayout> _sample_layout;

    Computed<Result> _statistics;
};
