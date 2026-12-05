// Test of GroupedStatistics (source/grouped_statistics.hpp) against a full recomputation.
//
// Builds without Qt, from a "Developer Command Prompt" or with vcvars64.bat:
//     cl /std:c++20 /EHsc /O2 /I..\source grouped_statistics_test.cpp
//     grouped_statistics_test.exe
#include "grouped_statistics.hpp"

#include <cstdio>
#include <random>
#include <vector>

namespace
{
    int failures = 0;

    void check( bool condition, const char* what, uint32_t group, uint32_t channel, double expected, double actual )
    {
        if( !condition && failures++ < 20 )
        {
            std::printf( "FAIL %s: group %u channel %u expected %.17g got %.17g\n", what, group, channel, expected, actual );
        }
    }

    // Brute force over the elements of each group
    void compare( const GroupedStatistics& statistics, const std::vector<float>& values, const std::vector<int32_t>& groups, uint32_t group_count, uint32_t channel_count )
    {
        for( uint32_t group = 0; group < group_count; ++group )
        {
            for( uint32_t channel = 0; channel < channel_count; ++channel )
            {
                auto sum = 0.0;
                auto count = uint64_t { 0 };
                auto minimum = std::numeric_limits<double>::infinity();
                auto maximum = -std::numeric_limits<double>::infinity();
                auto minimum_count = uint64_t { 0 };
                auto maximum_count = uint64_t { 0 };
                for( size_t element = 0; element < groups.size(); ++element )
                {
                    if( groups[element] != static_cast<int32_t>( group ) )
                    {
                        continue;
                    }
                    const auto value = static_cast<double>( values[element * channel_count + channel] );
                    if( !std::isfinite( value ) )
                    {
                        continue;
                    }
                    sum += value;
                    ++count;
                    if( value < minimum ) { minimum = value; minimum_count = 1; }
                    else if( value == minimum ) { ++minimum_count; }
                    if( value > maximum ) { maximum = value; maximum_count = 1; }
                    else if( value == maximum ) { ++maximum_count; }
                }

                const auto& actual = statistics.channel( group, channel );
                check( actual.count == count, "count", group, channel, static_cast<double>( count ), static_cast<double>( actual.count ) );
                check( std::abs( actual.sum - sum ) <= 1e-9 * std::max( 1.0, std::abs( sum ) ), "sum", group, channel, sum, actual.sum );
                check( actual.minimum == minimum, "minimum", group, channel, minimum, actual.minimum );
                check( actual.maximum == maximum, "maximum", group, channel, maximum, actual.maximum );
                check( actual.minimum_count == minimum_count, "minimum count", group, channel, static_cast<double>( minimum_count ), static_cast<double>( actual.minimum_count ) );
                check( actual.maximum_count == maximum_count, "maximum count", group, channel, static_cast<double>( maximum_count ), static_cast<double>( actual.maximum_count ) );
            }
        }
    }

    void run( uint32_t seed, bool integers )
    {
        auto random = std::mt19937 { seed };
        const auto element_count = 3000u;
        const auto channel_count = 7u;
        const auto group_count = 6u;    // e.g. 3 segments x 2 samples

        // Values: counts with many ties (zeros) or continuous values; some NaN and infinities
        auto values = std::vector<float>( element_count * channel_count );
        auto uniform = std::uniform_real_distribution<float> { -5.0f, 5.0f };
        auto poisson = std::poisson_distribution<int> { 1.5 };
        auto chance = std::uniform_real_distribution<double> { 0.0, 1.0 };
        for( auto& value : values )
        {
            const auto p = chance( random );
            if( p < 0.05 ) value = std::numeric_limits<float>::quiet_NaN();
            else if( p < 0.06 ) value = std::numeric_limits<float>::infinity();
            else value = integers ? static_cast<float>( poisson( random ) ) : uniform( random );
        }
        // One channel missing entirely in the elements of group 1 and 4 (a sample without it)
        auto groups = std::vector<int32_t>( element_count );
        auto pick_group = std::uniform_int_distribution<int32_t> { -1, static_cast<int32_t>( group_count ) - 1 };   // -1: gap
        for( auto& group : groups )
        {
            group = pick_group( random );
        }
        for( uint32_t element = 0; element < element_count; ++element )
        {
            if( groups[element] == 1 || groups[element] == 4 )
            {
                values[element * channel_count + 3] = std::numeric_limits<float>::quiet_NaN();
            }
        }

        // Full computation in two halves, merged (as the parallel computation does)
        auto statistics = GroupedStatistics { group_count, channel_count };
        auto second = GroupedStatistics { group_count, channel_count };
        for( uint32_t element = 0; element < element_count; ++element )
        {
            if( groups[element] >= 0 )
            {
                ( element < element_count / 2 ? statistics : second ).add( static_cast<uint32_t>( groups[element] ), values.data() + element * channel_count );
            }
        }
        statistics.merge( second );
        compare( statistics, values, groups, group_count, channel_count );

        // Edits: elements move between groups, sometimes many at once, sometimes a whole group empties
        auto pick_element = std::uniform_int_distribution<uint32_t> { 0, element_count - 1 };
        auto pick_target = std::uniform_int_distribution<int32_t> { 0, static_cast<int32_t>( group_count ) - 1 };
        for( int batch = 0; batch < 200; ++batch )
        {
            const auto moves = batch % 25 == 0 ? 2000u : 1u + random() % 60u;
            const auto target = pick_target( random );
            for( uint32_t move = 0; move < moves; ++move )
            {
                const auto element = pick_element( random );
                if( groups[element] < 0 )
                {
                    continue;   // gaps never change group
                }
                const auto previous = groups[element];
                const auto next = batch % 7 == 0 ? target : pick_target( random );
                if( previous == next )
                {
                    continue;
                }
                const auto* row = values.data() + element * channel_count;
                statistics.remove( static_cast<uint32_t>( previous ), row );
                statistics.add( static_cast<uint32_t>( next ), row );
                groups[element] = next;
            }

            if( statistics.needs_refresh() )
            {
                statistics.begin_refresh();
                for( uint32_t element = 0; element < element_count; ++element )
                {
                    if( groups[element] >= 0 && statistics.is_stale( static_cast<uint32_t>( groups[element] ) ) )
                    {
                        statistics.refresh( static_cast<uint32_t>( groups[element] ), values.data() + element * channel_count );
                    }
                }
                statistics.end_refresh();
            }
            compare( statistics, values, groups, group_count, channel_count );
        }

        // Combining groups 0 and 3 equals a group holding both
        auto combined = std::vector<GroupedStatistics::Channel>( channel_count );
        const uint32_t pair[] = { 0, 3 };
        statistics.combine( pair, 2, combined.data() );
        auto merged_groups = groups;
        for( auto& group : merged_groups )
        {
            group = ( group == 0 || group == 3 ) ? 0 : -1;
        }
        auto reference = GroupedStatistics { 1, channel_count };
        for( uint32_t element = 0; element < element_count; ++element )
        {
            if( merged_groups[element] == 0 )
            {
                reference.add( 0, values.data() + element * channel_count );
            }
        }
        for( uint32_t channel = 0; channel < channel_count; ++channel )
        {
            const auto& expected = reference.channel( 0, channel );
            check( combined[channel].count == expected.count, "combined count", 0, channel, static_cast<double>( expected.count ), static_cast<double>( combined[channel].count ) );
            check( combined[channel].minimum == expected.minimum, "combined minimum", 0, channel, expected.minimum, combined[channel].minimum );
            check( combined[channel].maximum == expected.maximum, "combined maximum", 0, channel, expected.maximum, combined[channel].maximum );
            check( std::abs( combined[channel].sum - expected.sum ) <= 1e-9 * std::max( 1.0, std::abs( expected.sum ) ), "combined sum", 0, channel, expected.sum, combined[channel].sum );
        }

        // Appending groups keeps the existing ones
        statistics.append_groups( 2 );
        check( statistics.group_count() == group_count + 2, "append", 0, 0, group_count + 2, statistics.group_count() );
        compare( statistics, values, groups, group_count, channel_count );
        check( statistics.channel( group_count + 1, 0 ).count == 0, "appended empty", group_count + 1, 0, 0, static_cast<double>( statistics.channel( group_count + 1, 0 ).count ) );
    }
}

int main()
{
    for( uint32_t seed = 1; seed <= 20; ++seed )
    {
        run( seed, seed % 2 == 0 );
    }
    if( failures )
    {
        std::printf( "%d check(s) failed\n", failures );
        return 1;
    }
    std::printf( "grouped_statistics: all checks passed\n" );
    return 0;
}
