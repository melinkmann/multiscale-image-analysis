#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

// Running per-channel statistics (sum, count, minimum, maximum) of groups of elements, for
// example one group per segment and sample (plan section 5, phase 2).
//
// Elements can move between groups: sums and counts follow exactly. For the extremes, each group
// also counts how many of its elements hold them; only when the last of those leaves the group is
// the extreme unknown ("stale") and has to be recomputed from the group's elements (refresh).
// Values that are not finite (NaN for missing, also infinities) are skipped.
//
// Plain C++ without Qt, so it can be tested on its own (tests/grouped_statistics_test.cpp).
class GroupedStatistics
{
public:
    struct Channel
    {
        double sum = 0.0;
        uint64_t count = 0;
        double minimum = std::numeric_limits<double>::infinity();
        double maximum = -std::numeric_limits<double>::infinity();
        uint64_t minimum_count = 0;     // elements holding the minimum
        uint64_t maximum_count = 0;

        double average() const noexcept
        {
            return count > 0 ? sum / static_cast<double>( count ) : std::numeric_limits<double>::quiet_NaN();
        }
    };

    GroupedStatistics() = default;
    GroupedStatistics( uint32_t group_count, uint32_t channel_count )
    {
        this->reset( group_count, channel_count );
    }

    void reset( uint32_t group_count, uint32_t channel_count )
    {
        _group_count = group_count;
        _channel_count = channel_count;
        _channels.assign( static_cast<size_t>( group_count ) * channel_count, Channel {} );
        _stale.assign( _channels.size(), 0 );
        _stale_groups.assign( group_count, 0 );
    }

    uint32_t group_count() const noexcept { return _group_count; }
    uint32_t channel_count() const noexcept { return _channel_count; }

    const Channel& channel( uint32_t group, uint32_t channel ) const
    {
        return _channels[static_cast<size_t>( group ) * _channel_count + channel];
    }
    const Channel* channels( uint32_t group ) const
    {
        return _channels.data() + static_cast<size_t>( group ) * _channel_count;
    }

    template<class T> void add( uint32_t group, const T* values )
    {
        auto* channels = this->mutable_channels( group );
        for( uint32_t index = 0; index < _channel_count; ++index )
        {
            const auto value = static_cast<double>( values[index] );
            if( !std::isfinite( value ) )
            {
                continue;
            }
            auto& channel = channels[index];
            channel.sum += value;
            ++channel.count;
            add_extremes( channel, value );
        }
    }

    template<class T> void remove( uint32_t group, const T* values )
    {
        auto* channels = this->mutable_channels( group );
        auto* stale = _stale.data() + static_cast<size_t>( group ) * _channel_count;
        for( uint32_t index = 0; index < _channel_count; ++index )
        {
            const auto value = static_cast<double>( values[index] );
            if( !std::isfinite( value ) )
            {
                continue;
            }

            auto& channel = channels[index];
            if( channel.count <= 1 )
            {
                // Last value of the channel: back to empty, exactly
                channel = Channel {};
                stale[index] = 0;
                continue;
            }
            channel.sum -= value;
            --channel.count;

            if( stale[index] )
            {
                continue;
            }
            if( value == channel.minimum && --channel.minimum_count == 0 )
            {
                stale[index] = 1;
                _stale_groups[group] = 1;
            }
            if( value == channel.maximum && --channel.maximum_count == 0 )
            {
                stale[index] = 1;
                _stale_groups[group] = 1;
            }
        }
    }

    // Adds all values of `other` (same group and channel count), group by group.
    void merge( const GroupedStatistics& other )
    {
        for( size_t index = 0; index < _channels.size(); ++index )
        {
            merge_channel( _channels[index], other._channels[index] );
            _stale[index] = _stale[index] || other._stale[index];
        }
        for( uint32_t group = 0; group < _group_count; ++group )
        {
            _stale_groups[group] = _stale_groups[group] || other._stale_groups[group];
        }
    }

    // Statistics of several groups together (for example the visible samples of a segment).
    // `result` must hold channel_count() channels.
    void combine( const uint32_t* groups, size_t group_count, Channel* result ) const
    {
        std::fill( result, result + _channel_count, Channel {} );
        for( size_t i = 0; i < group_count; ++i )
        {
            const auto* channels = this->channels( groups[i] );
            for( uint32_t index = 0; index < _channel_count; ++index )
            {
                merge_channel( result[index], channels[index] );
            }
        }
    }

    // Appends empty groups (for example for a new segment)
    void append_groups( uint32_t count )
    {
        _group_count += count;
        _channels.resize( static_cast<size_t>( _group_count ) * _channel_count, Channel {} );
        _stale.resize( _channels.size(), 0 );
        _stale_groups.resize( _group_count, 0 );
    }

    // ----- Recomputing unknown extremes ----- //
    //
    //     if( statistics.needs_refresh() ) {
    //         statistics.begin_refresh();
    //         for every element: if( statistics.is_stale( group ) ) statistics.refresh( group, values );
    //         statistics.end_refresh();
    //     }

    bool needs_refresh() const noexcept
    {
        return std::find( _stale_groups.begin(), _stale_groups.end(), uint8_t { 1 } ) != _stale_groups.end();
    }
    bool is_stale( uint32_t group ) const
    {
        return _stale_groups[group] != 0;
    }
    void begin_refresh()
    {
        for( size_t index = 0; index < _channels.size(); ++index )
        {
            if( _stale[index] )
            {
                auto& channel = _channels[index];
                channel.minimum = std::numeric_limits<double>::infinity();
                channel.maximum = -std::numeric_limits<double>::infinity();
                channel.minimum_count = 0;
                channel.maximum_count = 0;
            }
        }
    }
    template<class T> void refresh( uint32_t group, const T* values )
    {
        auto* channels = this->mutable_channels( group );
        const auto* stale = _stale.data() + static_cast<size_t>( group ) * _channel_count;
        for( uint32_t index = 0; index < _channel_count; ++index )
        {
            if( !stale[index] )
            {
                continue;
            }
            const auto value = static_cast<double>( values[index] );
            if( std::isfinite( value ) )
            {
                add_extremes( channels[index], value );
            }
        }
    }
    void end_refresh()
    {
        std::fill( _stale.begin(), _stale.end(), uint8_t { 0 } );
        std::fill( _stale_groups.begin(), _stale_groups.end(), uint8_t { 0 } );
    }

private:
    Channel* mutable_channels( uint32_t group )
    {
        return _channels.data() + static_cast<size_t>( group ) * _channel_count;
    }

    static void add_extremes( Channel& channel, double value )
    {
        if( value < channel.minimum )
        {
            channel.minimum = value;
            channel.minimum_count = 1;
        }
        else if( value == channel.minimum )
        {
            ++channel.minimum_count;
        }

        if( value > channel.maximum )
        {
            channel.maximum = value;
            channel.maximum_count = 1;
        }
        else if( value == channel.maximum )
        {
            ++channel.maximum_count;
        }
    }

    static void merge_channel( Channel& target, const Channel& source )
    {
        if( source.count == 0 )
        {
            return;
        }
        target.sum += source.sum;
        target.count += source.count;

        if( source.minimum < target.minimum )
        {
            target.minimum = source.minimum;
            target.minimum_count = source.minimum_count;
        }
        else if( source.minimum == target.minimum )
        {
            target.minimum_count += source.minimum_count;
        }

        if( source.maximum > target.maximum )
        {
            target.maximum = source.maximum;
            target.maximum_count = source.maximum_count;
        }
        else if( source.maximum == target.maximum )
        {
            target.maximum_count += source.maximum_count;
        }
    }

    uint32_t _group_count = 0;
    uint32_t _channel_count = 0;
    std::vector<Channel> _channels;         // group by group, channel_count each
    std::vector<uint8_t> _stale;            // per group and channel: extremes unknown
    std::vector<uint8_t> _stale_groups;     // per group: any channel stale
};
