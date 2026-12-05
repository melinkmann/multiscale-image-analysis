#include "segment_statistics.hpp"

#include "sample_layout.hpp"
#include "segmentation.hpp"

#include <algorithm>
#include <thread>

namespace
{
    // Group of an element: segment_number * sample_count + sample, -1 for gaps between samples
    int64_t element_group( const Array<uint16_t>* element_samples, uint32_t sample_count, uint32_t element_index, uint32_t segment_number )
    {
        auto sample = uint32_t { 0 };
        if( element_samples )
        {
            const auto value = ( *element_samples )[element_index];
            if( value == 0 )
            {
                return -1;
            }
            sample = static_cast<uint32_t>( value ) - 1;
        }
        return static_cast<int64_t>( segment_number ) * sample_count + sample;
    }
}

SegmentStatistics::SegmentStatistics( const Dataset& dataset, QSharedPointer<const Segmentation> segmentation, QSharedPointer<const SampleLayout> sample_layout )
    : QObject {}
    , _dataset { dataset }
    , _segmentation { segmentation }
{
    QObject::connect( &dataset, &Dataset::intensities_changed, this, &SegmentStatistics::invalidate );

    if( segmentation )
    {
        QObject::connect( segmentation.get(), &Segmentation::segment_numbers_edited, this, &SegmentStatistics::apply_edit );
        QObject::connect( segmentation.get(), &Segmentation::segment_numbers_changed, this, [this]
        {
            if( _edit_applied )
            {
                _edit_applied = false;
                _visible.reset();
                emit changed();
            }
            else
            {
                this->invalidate();
            }
        } );
        QObject::connect( segmentation.get(), &Segmentation::segment_appended, this, &SegmentStatistics::append_segment );
        QObject::connect( segmentation.get(), &Segmentation::segment_removed, this, &SegmentStatistics::invalidate );
    }

    this->update_sample_layout( std::move( sample_layout ) );
}

void SegmentStatistics::update_sample_layout( QSharedPointer<const SampleLayout> sample_layout )
{
    if( _sample_layout == sample_layout )
    {
        return;
    }
    if( _sample_layout )
    {
        QObject::disconnect( _sample_layout.get(), nullptr, this, nullptr );
    }
    _sample_layout = std::move( sample_layout );
    if( _sample_layout )
    {
        QObject::connect( _sample_layout.get(), &SampleLayout::visibility_changed, this, [this]
        {
            _visible.reset();
            emit changed();
        } );
        QObject::connect( _sample_layout.get(), &SampleLayout::layout_changed, this, &SegmentStatistics::invalidate );
    }
    this->invalidate();
}

uint32_t SegmentStatistics::segment_count() const
{
    this->ensure();
    return _statistics.group_count() / _sample_count;
}
uint32_t SegmentStatistics::sample_count() const
{
    this->ensure();
    return _sample_count;
}

const Array<Dataset::Statistics>& SegmentStatistics::visible() const
{
    this->ensure();
    if( !_visible.has_value() )
    {
        const auto segment_count = _statistics.group_count() / _sample_count;
        auto visible = Array<Dataset::Statistics> { segment_count, Dataset::Statistics {} };

        auto groups = std::vector<uint32_t> {};
        auto channels = std::vector<GroupedStatistics::Channel>( _statistics.channel_count() );
        for( uint32_t segment_number = 0; segment_number < segment_count; ++segment_number )
        {
            groups.clear();
            for( uint32_t sample = 0; sample < _sample_count; ++sample )
            {
                if( !_uses_layout || _sample_layout->sample( sample ).visible )
                {
                    groups.push_back( segment_number * _sample_count + sample );
                }
            }
            _statistics.combine( groups.data(), groups.size(), channels.data() );
            visible[segment_number] = this->to_statistics( channels.data() );
        }
        _visible = std::move( visible );
    }
    return *_visible;
}

Dataset::Statistics SegmentStatistics::statistics( uint32_t segment_number, uint32_t sample_index ) const
{
    this->ensure();
    if( sample_index >= _sample_count || static_cast<uint64_t>( segment_number ) * _sample_count + sample_index >= _statistics.group_count() )
    {
        auto empty = std::vector<GroupedStatistics::Channel>( _statistics.channel_count() );
        return this->to_statistics( empty.data() );
    }
    return this->to_statistics( _statistics.channels( segment_number * _sample_count + sample_index ) );
}
uint64_t SegmentStatistics::element_count( uint32_t segment_number, uint32_t sample_index ) const
{
    this->ensure();
    const auto group = static_cast<uint64_t>( segment_number ) * _sample_count + sample_index;
    return sample_index < _sample_count && group < _element_counts.size() ? _element_counts[group] : 0;
}

Dataset::Statistics SegmentStatistics::combined( int32_t segment_number, int32_t sample_index ) const
{
    this->ensure();
    const auto segment_count = _statistics.group_count() / _sample_count;

    auto groups = std::vector<uint32_t> {};
    for( uint32_t segment = 0; segment < segment_count; ++segment )
    {
        if( segment_number >= 0 && segment != static_cast<uint32_t>( segment_number ) )
        {
            continue;
        }
        for( uint32_t sample = 0; sample < _sample_count; ++sample )
        {
            // Without a layout, everything is sample 0, whichever sample was asked for
            const auto wanted = sample_index < 0
                ? ( !_uses_layout || _sample_layout->sample( sample ).visible )
                : ( !_uses_layout || sample == static_cast<uint32_t>( sample_index ) );
            if( wanted )
            {
                groups.push_back( segment * _sample_count + sample );
            }
        }
    }

    auto channels = std::vector<GroupedStatistics::Channel>( _statistics.channel_count() );
    _statistics.combine( groups.data(), groups.size(), channels.data() );
    return this->to_statistics( channels.data() );
}

void SegmentStatistics::invalidate()
{
    _valid = false;
    _visible.reset();
    emit changed();
}

void SegmentStatistics::apply_edit( const SegmentationEdit& edit )
{
    _edit_applied = true;
    _visible.reset();
    if( !_valid )
    {
        return;     // computed from scratch when needed
    }

    const auto segmentation = _segmentation.lock();
    if( !segmentation || segmentation->segment_count() * _sample_count != _statistics.group_count() )
    {
        _valid = false;
        return;
    }

    // Large edits (a new clustering, ...): a full computation is about as fast and starts afresh
    if( edit.elements.size() > _dataset.element_count() / 4 )
    {
        _valid = false;
        return;
    }

    const auto* element_samples = this->element_samples();
    const auto group_count = static_cast<int64_t>( _statistics.group_count() );
    _dataset.visit( [&] ( const auto& dataset )
    {
        const auto* values = dataset.intensities().data();
        const auto channel_count = static_cast<size_t>( dataset.channel_count() );

        for( size_t i = 0; i < edit.elements.size(); ++i )
        {
            const auto element_index = edit.elements[i];
            const auto previous = element_group( element_samples, _sample_count, element_index, edit.previous_numbers[i] );
            const auto current = element_group( element_samples, _sample_count, element_index, segmentation->segment_number( element_index ) );
            if( previous < 0 || current < 0 )
            {
                continue;   // gap between samples
            }
            if( previous >= group_count || current >= group_count )
            {
                _valid = false;
                return;
            }

            const auto* row = values + static_cast<size_t>( element_index ) * channel_count;
            _statistics.remove( static_cast<uint32_t>( previous ), row );
            _statistics.add( static_cast<uint32_t>( current ), row );
            --_element_counts[static_cast<size_t>( previous )];
            ++_element_counts[static_cast<size_t>( current )];
        }
    } );
}

void SegmentStatistics::append_segment()
{
    _visible.reset();
    if( _valid )
    {
        // Segments are appended at the end: their groups too
        _statistics.append_groups( _sample_count );
        _element_counts.resize( _statistics.group_count(), 0 );
    }
    emit changed();
}

void SegmentStatistics::ensure() const
{
    const auto segmentation = _segmentation.lock();
    const auto segment_count = segmentation ? segmentation->segment_count() : 1u;
    if( _valid && segment_count * _sample_count != _statistics.group_count() )
    {
        _valid = false;
    }

    if( !_valid )
    {
        this->compute();
    }
    else if( _statistics.needs_refresh() )
    {
        this->refresh();
    }
}

void SegmentStatistics::compute() const
{
    Console::info( "SegmentStatistics::compute" );

    const auto segmentation = _segmentation.lock();
    const auto* element_samples = this->element_samples();     // computes the layout's cache before the threads start
    _uses_layout = element_samples != nullptr;
    _sample_count = _uses_layout ? _sample_layout->sample_count() : 1u;

    const auto segment_count = segmentation ? segmentation->segment_count() : 1u;
    const auto group_count = segment_count * _sample_count;
    const auto channel_count = _dataset.channel_count();

    _statistics.reset( group_count, channel_count );
    _element_counts.assign( group_count, 0 );
    _visible.reset();
    _valid = true;

    if( !segmentation || segmentation->element_count() != _dataset.element_count() )
    {
        return;
    }

    _dataset.visit( [&] ( const auto& dataset )
    {
        const auto* values = dataset.intensities().data();
        const auto element_count = dataset.element_count();
        const auto& segment_numbers = segmentation->segment_numbers();
        const auto sample_count = _sample_count;

        // In parallel over blocks of elements, then merged
        const auto thread_count = element_count < 65536 ? 1u : std::clamp( std::thread::hardware_concurrency(), 1u, 8u );
        const auto block = ( element_count + thread_count - 1 ) / thread_count;

        auto partials = std::vector<GroupedStatistics>( thread_count );
        auto partial_counts = std::vector<std::vector<uint64_t>>( thread_count );
        auto work = [&] ( uint32_t thread_index )
        {
            auto& statistics = partials[thread_index];
            auto& counts = partial_counts[thread_index];
            statistics.reset( group_count, channel_count );
            counts.assign( group_count, 0 );

            const auto begin = std::min( element_count, thread_index * block );
            const auto end = std::min( element_count, begin + block );
            for( auto element_index = begin; element_index < end; ++element_index )
            {
                const auto group = element_group( element_samples, sample_count, element_index, segment_numbers[element_index] );
                if( group < 0 || group >= static_cast<int64_t>( group_count ) )
                {
                    continue;
                }
                statistics.add( static_cast<uint32_t>( group ), values + static_cast<size_t>( element_index ) * channel_count );
                ++counts[static_cast<size_t>( group )];
            }
        };

        if( thread_count == 1 )
        {
            work( 0 );
        }
        else
        {
            auto threads = std::vector<std::thread> {};
            threads.reserve( thread_count );
            for( uint32_t thread_index = 0; thread_index < thread_count; ++thread_index )
            {
                threads.emplace_back( work, thread_index );
            }
            for( auto& thread : threads )
            {
                thread.join();
            }
        }

        for( uint32_t thread_index = 0; thread_index < thread_count; ++thread_index )
        {
            _statistics.merge( partials[thread_index] );
            for( uint32_t group = 0; group < group_count; ++group )
            {
                _element_counts[group] += partial_counts[thread_index][group];
            }
        }
    } );
}

void SegmentStatistics::refresh() const
{
    const auto segmentation = _segmentation.lock();
    if( !segmentation || segmentation->element_count() != _dataset.element_count() )
    {
        _statistics.end_refresh();
        return;
    }

    const auto* element_samples = this->element_samples();
    const auto group_count = static_cast<int64_t>( _statistics.group_count() );
    _dataset.visit( [&] ( const auto& dataset )
    {
        const auto* values = dataset.intensities().data();
        const auto channel_count = static_cast<size_t>( dataset.channel_count() );
        const auto& segment_numbers = segmentation->segment_numbers();

        _statistics.begin_refresh();
        for( uint32_t element_index = 0; element_index < dataset.element_count(); ++element_index )
        {
            const auto group = element_group( element_samples, _sample_count, element_index, segment_numbers[element_index] );
            if( group >= 0 && group < group_count && _statistics.is_stale( static_cast<uint32_t>( group ) ) )
            {
                _statistics.refresh( static_cast<uint32_t>( group ), values + static_cast<size_t>( element_index ) * channel_count );
            }
        }
        _statistics.end_refresh();
    } );
}

const Array<uint16_t>* SegmentStatistics::element_samples() const
{
    if( _sample_layout && _sample_layout->sample_count() > 0 && _sample_layout->element_count() == _dataset.element_count() )
    {
        return &_sample_layout->element_samples();
    }
    return nullptr;
}

Dataset::Statistics SegmentStatistics::to_statistics( const GroupedStatistics::Channel* channels ) const
{
    // As before projects: a channel without values has average NaN and extremes at the limits
    const auto channel_count = _statistics.channel_count();
    auto statistics = Dataset::Statistics {};
    statistics.channel_minimums = Array<double> { channel_count, std::numeric_limits<double>::max() };
    statistics.channel_maximums = Array<double> { channel_count, std::numeric_limits<double>::lowest() };
    statistics.channel_averages = Array<double> { channel_count, std::numeric_limits<double>::quiet_NaN() };

    statistics.minimum = std::numeric_limits<double>::max();
    statistics.maximum = std::numeric_limits<double>::lowest();
    statistics.average = 0.0;

    auto present_channels = uint32_t { 0 };
    for( uint32_t channel_index = 0; channel_index < channel_count; ++channel_index )
    {
        const auto& channel = channels[channel_index];
        if( channel.count == 0 )
        {
            continue;
        }
        statistics.channel_minimums[channel_index] = channel.minimum;
        statistics.channel_maximums[channel_index] = channel.maximum;
        statistics.channel_averages[channel_index] = channel.average();

        statistics.minimum = std::min( statistics.minimum, channel.minimum );
        statistics.maximum = std::max( statistics.maximum, channel.maximum );
        statistics.average += statistics.channel_averages[channel_index];
        ++present_channels;
    }
    statistics.average = present_channels > 0 ? statistics.average / present_channels : std::numeric_limits<double>::quiet_NaN();
    return statistics;
}
