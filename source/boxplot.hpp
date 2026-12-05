#pragma once
#include "utility.hpp"

#include <qobject.h>
#include <qsharedpointer.h>

class Feature;
class SampleLayout;
class Segmentation;

// ----- GroupedBoxplot ----- //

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
    };

    GroupedBoxplot();

    QSharedPointer<const Segmentation> segmentation() const;
    void update_segmentation( QSharedPointer<const Segmentation> segmentation );

    QSharedPointer<const Feature> feature() const;
    void update_feature( QSharedPointer<const Feature> feature );

    const Array<Statistics>& statistics() const;

    // Projects with several samples: only elements of visible samples count
    void update_sample_layout( QSharedPointer<const SampleLayout> sample_layout );

signals:
    void segmentation_changed( QSharedPointer<const Segmentation> segmentation );
    void feature_changed( QSharedPointer<const Feature> feature );
    void statistics_changed();

private:
    Array<Statistics> compute_statistics() const;

    QWeakPointer<const Segmentation> _segmentation;
    QWeakPointer<const Feature> _feature;
    QSharedPointer<const SampleLayout> _sample_layout;

    Computed<Array<Statistics>> _statistics;
};