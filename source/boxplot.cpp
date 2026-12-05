#include "boxplot.hpp"

#include "element_grouping.hpp"
#include "feature.hpp"
#include "sample_layout.hpp"

namespace
{
    GroupedBoxplot::Statistics feature_statistics( const Feature& feature )
    {
        const auto& extremes = feature.extremes();
        const auto& moments = feature.moments();
        const auto& quantiles = feature.quantiles();

        auto count = uint64_t { 0 };
        for( const auto value : feature.values() )
        {
            if( !std::isnan( value ) )
            {
                ++count;
            }
        }

        return GroupedBoxplot::Statistics {
            extremes.minimum,
            extremes.maximum,
            moments.average,
            moments.standard_deviation,
            quantiles.lower_quartile,
            quantiles.upper_quartile,
            quantiles.median,
            count
        };
    }
}

// ----- GroupedBoxplot ----- //

GroupedBoxplot::GroupedBoxplot() : QObject {}
{
    _statistics.initialize( std::bind( &GroupedBoxplot::compute_statistics, this ) );
    QObject::connect( this, &GroupedBoxplot::grouping_changed, &_statistics, &ComputedObject::invalidate );
    QObject::connect( this, &GroupedBoxplot::feature_changed, &_statistics, &ComputedObject::invalidate );

    QObject::connect( &_statistics, &ComputedObject::changed, this, &GroupedBoxplot::statistics_changed );
}

QSharedPointer<const ElementGrouping> GroupedBoxplot::grouping() const
{
    return _grouping;
}
void GroupedBoxplot::update_grouping( QSharedPointer<const ElementGrouping> grouping )
{
    if( _grouping != grouping )
    {
        if( _grouping )
        {
            QObject::disconnect( _grouping.get(), nullptr, this, nullptr );
        }
        if( _grouping = grouping )
        {
            QObject::connect( _grouping.get(), &ElementGrouping::groups_changed, this, [this] { _statistics.invalidate(); } );
        }
        emit grouping_changed( grouping );
    }
}

QSharedPointer<const Feature> GroupedBoxplot::feature() const
{
    return _feature.lock();
}
void GroupedBoxplot::update_feature( QSharedPointer<const Feature> feature )
{
    if( _feature != feature )
    {
        if( auto feature = _feature.lock() )
        {
            QObject::disconnect( feature.get(), nullptr, this, nullptr );
            QObject::disconnect( feature.get(), nullptr, &_statistics, nullptr );
        }

        if( _feature = feature )
        {
            QObject::connect( feature.get(), &Feature::values_changed, &_statistics, &ComputedObject::invalidate );
            QObject::connect( feature.get(), &QObject::destroyed, &_statistics, &ComputedObject::invalidate );
        }

        emit feature_changed( feature );
    }
}

void GroupedBoxplot::update_sample_layout( QSharedPointer<const SampleLayout> sample_layout )
{
    if( _sample_layout != sample_layout )
    {
        if( _sample_layout )
        {
            QObject::disconnect( _sample_layout.get(), nullptr, this, nullptr );
        }
        if( _sample_layout = sample_layout )
        {
            QObject::connect( _sample_layout.get(), &SampleLayout::visibility_changed, this, [this] { _statistics.invalidate(); } );
            QObject::connect( _sample_layout.get(), &SampleLayout::layout_changed, this, [this] { _statistics.invalidate(); } );
        }
        _statistics.invalidate();
    }
}

const Array<GroupedBoxplot::Statistics>& GroupedBoxplot::statistics() const
{
    return _statistics->groups;
}
const GroupedBoxplot::Statistics& GroupedBoxplot::overall() const
{
    return _statistics->overall;
}

GroupedBoxplot::Result GroupedBoxplot::compute_statistics() const
{
    Console::info( "GroupedBoxplot::compute_statistics" );

    auto result = Result {};
    const auto feature = _feature.lock();
    if( !feature )
    {
        return result;
    }

    // All pixels of the visible samples
    const auto visible_elements = SampleLayout::visible_elements( _sample_layout.get(), feature->element_count() );
    if( visible_elements.filters() )
    {
        auto elements = std::vector<uint32_t> {};
        elements.reserve( feature->element_count() );
        for( uint32_t element_index = 0; element_index < feature->element_count(); ++element_index )
        {
            if( visible_elements.contains( element_index ) )
            {
                elements.push_back( element_index );
            }
        }
        auto element_filter_feature = ElementFilterFeature { feature, std::move( elements ) };
        result.overall = feature_statistics( element_filter_feature );
    }
    else
    {
        result.overall = feature_statistics( *feature );
    }

    // Each group
    if( _grouping )
    {
        auto group_elements = _grouping->group_elements();
        result.groups = Array<Statistics> { group_elements.size(), Statistics {} };
        for( size_t group = 0; group < group_elements.size(); ++group )
        {
            auto element_filter_feature = ElementFilterFeature { feature, std::move( group_elements[group] ) };
            result.groups[group] = feature_statistics( element_filter_feature );
        }
    }

    return result;
}
