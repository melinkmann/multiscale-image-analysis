#pragma once
#include "json.hpp"

#include <optional>
#include <vector>

#include <qstring.h>
#include <qstringlist.h>

// Channel alignment across samples of one technique (plan section 4.2). C++ port of
// prototypes/mia_multisample/channel_matching.py; the tests there describe the behaviour.
//
// A technique has one list of project channels. When a sample's file is added, its channels are
// matched against that list in stages, each stage only considering channels still unassigned:
// 1. exact name (including names matched earlier, kept as aliases),
// 2. normalised name (56Fe = Fe56 = [56Fe]+, Fe Ka = Fe-Ka = Fe K-alpha),
// 3. position within a tolerance, for channels whose names carry no identity (bare m/z values).
// A channel with several candidates, or several channels claiming the same project channel, is a
// conflict and stays unassigned until the user resolves it. Channels that match nothing become
// new project channels, missing in the other samples.
namespace channel_alignment
{
    struct ParsedName
    {
        enum class Kind { eEmpty, eNumeric, eIsotope, eXrayLine, eGeneric };

        std::optional<QString> key;     // normalised identity; empty if the name carries none
        Kind kind = Kind::eEmpty;
        std::optional<double> value;    // numeric value of a purely numeric name
    };
    ParsedName parse_name( const QString& name );

    struct Options
    {
        std::optional<double> absolute_tolerance = 0.01;
        std::optional<double> relative_tolerance_ppm;
        // Also match channels with meaningful but different names by position. Off by default,
        // because overlapping lines (As Ka 10.54 keV, Pb La 10.55 keV) would be merged.
        bool match_named_by_position = false;

        bool within( double a, double b ) const;

        nlohmann::json to_json() const;
        static Options from_json( const nlohmann::json& json );
    };

    struct SourceChannel
    {
        QString name;
        std::optional<double> position;

        // Position, or the numeric value of the name if no position was given
        std::optional<double> effective_position() const;
    };

    struct ProjectChannel
    {
        QString name;
        std::optional<double> position;
        QStringList aliases;            // every name this channel has been matched under

        std::vector<QString> keys() const;
        bool has_named_identity() const;

        nlohmann::json to_json() const;
        static ProjectChannel from_json( const nlohmann::json& json );
    };

    enum class Rule { eNone, eReference, eExact, eNormalized, ePosition, eNew, eManual };
    QString rule_name( Rule rule );

    struct Issue
    {
        bool conflict = false;          // conflicts block, warnings inform
        uint32_t channel = 0;           // source channel
        std::vector<uint32_t> candidates;
        QString message;
    };

    // The result of matching one sample's channels against a technique's project channels.
    class Alignment
    {
    public:
        std::vector<ProjectChannel> project_channels;
        std::vector<int32_t> source_indices;    // per project channel: source channel, -1 if missing
        std::vector<Rule> rules;                // per project channel
        std::vector<int32_t> previous_indices;  // per project channel: index before matching, -1 if new
        std::vector<SourceChannel> source_channels;
        std::vector<Issue> issues;
        Options options;

        std::vector<const Issue*> conflicts() const;
        std::vector<const Issue*> warnings() const;
        bool is_resolved() const;

        // Source channels not used by any project channel (unresolved conflicts)
        std::vector<uint32_t> unassigned() const;
        // Names of project channels this sample lacks
        QStringList missing() const;
        uint32_t new_channel_count() const;

        // Manual corrections. A source channel assigned elsewhere moves.
        void assign( uint32_t project_index, std::optional<uint32_t> source_index );
        uint32_t add_as_new( uint32_t source_index );

        // Orders project channels by position if every channel has one, as MIA's importers do.
        void sort_by_position();

    private:
        void prune_new_without_source();
        void reorder( const std::vector<uint32_t>& order );
    };

    // Matches `source` against `project`. With an empty project, the source defines it.
    Alignment align( const std::vector<ProjectChannel>& project, const std::vector<SourceChannel>& source, const Options& options );
}
