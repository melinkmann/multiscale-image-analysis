#include "channel_alignment.hpp"

#include <algorithm>
#include <cmath>
#include <functional>
#include <map>
#include <numeric>
#include <set>
#include <unordered_map>

#include <qregularexpression.h>

namespace channel_alignment
{
    namespace
    {
        const QStringList& elements()
        {
            static const auto list = QString {
                "H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As Se Br Kr "
                "Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb "
                "Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn Fr Ra Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm Md No Lr"
            }.split( ' ', Qt::SkipEmptyParts );
            return list;
        }

        std::optional<QString> element( const QString& text )
        {
            static const auto by_lower = [] ()
            {
                auto map = std::unordered_map<std::string, QString> {};
                for( const auto& symbol : elements() )
                {
                    map[symbol.toLower().toStdString()] = symbol;
                }
                return map;
            }();
            const auto iterator = by_lower.find( text.toLower().toStdString() );
            if( iterator == by_lower.end() )
            {
                return std::nullopt;
            }
            return iterator->second;
        }

        std::optional<double> parse_number( const QString& text )
        {
            auto copy = text;
            copy.replace( ',', '.' );
            auto ok = false;
            const auto value = copy.trimmed().toDouble( &ok );
            if( !ok || !std::isfinite( value ) )
            {
                return std::nullopt;
            }
            return value;
        }

        QString format_number( double value )
        {
            return QString::number( value, 'g', 6 );
        }

        QString quoted_names( const std::vector<ProjectChannel>& project, const std::vector<uint32_t>& indices )
        {
            auto names = QStringList {};
            for( const auto index : indices )
            {
                names.append( "'" + project[index].name + "'" );
            }
            return names.join( ", " );
        }
    }

    // ----- parse_name ----- //

    ParsedName parse_name( const QString& name )
    {
        static const auto qualifier_pattern = QRegularExpression { R"(^(.*?)\s*\(([^()]*)\)\s*$)" };
        static const auto mass_first_pattern = QRegularExpression { R"(^\[?\s*(\d{1,3})\s*[-_ ]?\s*([A-Za-z]{1,2})\s*\]?\s*(\+*|-*)$)" };
        static const auto element_first_pattern = QRegularExpression { R"(^\[?\s*([A-Za-z]{1,2})\s*[-_ ]?\s*(\d{1,3})\s*\]?\s*(\+*|-*)$)" };
        static const auto xray_line_pattern = QRegularExpression {
            QString { R"(^([A-Za-z]{1,2}?)\s*[-_ ]?\s*([KLM])\s*[-_ ]?\s*(alpha|beta|gamma|a|b|g|\x{03B1}|\x{03B2}|\x{03B3})?\s*([1-3])?$)" },
            QRegularExpression::CaseInsensitiveOption
        };
        static const auto punctuation_pattern = QRegularExpression { R"([\s\-_.,:;()\[\]{}+/\\])" };

        auto text = name.trimmed();
        if( text.isEmpty() )
        {
            return ParsedName { std::nullopt, ParsedName::Kind::eEmpty, std::nullopt };
        }

        if( const auto value = parse_number( text ) )
        {
            return ParsedName { std::nullopt, ParsedName::Kind::eNumeric, value };
        }

        // Resolution modes of sector-field ICP-MS are part of a channel's identity; other
        // bracketed suffixes such as units ("(cps)") are not.
        auto qualifier = QString {};
        if( const auto match = qualifier_pattern.match( text ); match.hasMatch() )
        {
            text = match.captured( 1 ).trimmed();
            const auto inner = match.captured( 2 ).trimmed();
            const auto lower = inner.toLower();
            if( lower == "lr" || lower == "mr" || lower == "hr" )
            {
                qualifier = "(" + inner.toUpper() + ")";
            }
        }

        const auto isotope = [&] ( const QRegularExpression& pattern, int mass_group, int element_group ) -> std::optional<ParsedName>
        {
            const auto match = pattern.match( text );
            if( !match.hasMatch() )
            {
                return std::nullopt;
            }
            const auto symbol = element( match.captured( element_group ) );
            if( !symbol )
            {
                return std::nullopt;
            }
            auto charge = match.captured( 3 );
            if( charge == "+" )
            {
                charge.clear();
            }
            const auto mass = match.captured( mass_group ).toInt();
            return ParsedName { QString::number( mass ) + *symbol + charge + qualifier, ParsedName::Kind::eIsotope, std::nullopt };
        };
        if( auto parsed = isotope( mass_first_pattern, 1, 2 ) )
        {
            return *parsed;
        }
        if( auto parsed = isotope( element_first_pattern, 2, 1 ) )
        {
            return *parsed;
        }

        if( const auto match = xray_line_pattern.match( text ); match.hasMatch() )
        {
            if( const auto symbol = element( match.captured( 1 ) ) )
            {
                const auto line = match.captured( 3 ).toLower();
                auto suffix = QString {};
                if( line == "alpha" || line == "a" || line == QString { QChar { 0x03B1 } } ) suffix = "a";
                else if( line == "beta" || line == "b" || line == QString { QChar { 0x03B2 } } ) suffix = "b";
                else if( line == "gamma" || line == "g" || line == QString { QChar { 0x03B3 } } ) suffix = "g";

                const auto key = *symbol + " " + match.captured( 2 ).toUpper() + suffix + match.captured( 4 ) + qualifier;
                return ParsedName { key, ParsedName::Kind::eXrayLine, std::nullopt };
            }
        }

        auto key = name.toLower();
        key.remove( punctuation_pattern );
        if( key.isEmpty() )
        {
            return ParsedName { std::nullopt, ParsedName::Kind::eGeneric, std::nullopt };
        }
        return ParsedName { key, ParsedName::Kind::eGeneric, std::nullopt };
    }

    // ----- Options ----- //

    bool Options::within( double a, double b ) const
    {
        const auto difference = std::abs( a - b );
        if( absolute_tolerance && difference <= *absolute_tolerance * ( 1.0 + 1e-9 ) )
        {
            return true;
        }
        if( relative_tolerance_ppm && difference <= *relative_tolerance_ppm * 1e-6 * std::max( std::abs( a ), std::abs( b ) ) * ( 1.0 + 1e-9 ) )
        {
            return true;
        }
        return false;
    }

    nlohmann::json Options::to_json() const
    {
        auto json = nlohmann::json::object();
        json["absolute_tolerance"] = absolute_tolerance ? nlohmann::json( *absolute_tolerance ) : nlohmann::json( nullptr );
        json["relative_tolerance_ppm"] = relative_tolerance_ppm ? nlohmann::json( *relative_tolerance_ppm ) : nlohmann::json( nullptr );
        json["match_named_by_position"] = match_named_by_position;
        return json;
    }
    Options Options::from_json( const nlohmann::json& json )
    {
        auto options = Options {};
        if( !json.is_object() )
        {
            return options;
        }
        if( json.contains( "absolute_tolerance" ) )
        {
            options.absolute_tolerance = json["absolute_tolerance"].is_number() ? std::optional<double> { json["absolute_tolerance"].get<double>() } : std::nullopt;
        }
        if( json.contains( "relative_tolerance_ppm" ) && json["relative_tolerance_ppm"].is_number() )
        {
            options.relative_tolerance_ppm = json["relative_tolerance_ppm"].get<double>();
        }
        options.match_named_by_position = json.value( "match_named_by_position", false );
        return options;
    }

    // ----- SourceChannel / ProjectChannel ----- //

    std::optional<double> SourceChannel::effective_position() const
    {
        if( position )
        {
            return position;
        }
        return parse_name( name ).value;
    }

    std::vector<QString> ProjectChannel::keys() const
    {
        auto keys = std::vector<QString> {};
        auto names = aliases;
        if( !names.contains( name ) )
        {
            names.append( name );
        }
        for( const auto& alias : names )
        {
            if( const auto key = parse_name( alias ).key; key && std::find( keys.begin(), keys.end(), *key ) == keys.end() )
            {
                keys.push_back( *key );
            }
        }
        return keys;
    }
    bool ProjectChannel::has_named_identity() const
    {
        return !this->keys().empty();
    }

    nlohmann::json ProjectChannel::to_json() const
    {
        auto json = nlohmann::json::object();
        json["name"] = name.toStdString();
        json["position"] = position ? nlohmann::json( *position ) : nlohmann::json( nullptr );
        auto json_aliases = nlohmann::json::array();
        for( const auto& alias : aliases )
        {
            json_aliases.push_back( alias.toStdString() );
        }
        json["aliases"] = json_aliases;
        return json;
    }
    ProjectChannel ProjectChannel::from_json( const nlohmann::json& json )
    {
        auto channel = ProjectChannel {};
        channel.name = QString::fromStdString( json.value( "name", std::string {} ) );
        if( json.contains( "position" ) && json["position"].is_number() )
        {
            channel.position = json["position"].get<double>();
        }
        if( json.contains( "aliases" ) && json["aliases"].is_array() )
        {
            for( const auto& alias : json["aliases"] )
            {
                channel.aliases.append( QString::fromStdString( alias.get<std::string>() ) );
            }
        }
        if( !channel.aliases.contains( channel.name ) )
        {
            channel.aliases.append( channel.name );
        }
        return channel;
    }

    QString rule_name( Rule rule )
    {
        switch( rule )
        {
            case Rule::eReference:  return "reference";
            case Rule::eExact:      return "exact name";
            case Rule::eNormalized: return "normalised name";
            case Rule::ePosition:   return "position";
            case Rule::eNew:        return "new";
            case Rule::eManual:     return "manual";
            default:                return "";
        }
    }

    // ----- Alignment ----- //

    std::vector<const Issue*> Alignment::conflicts() const
    {
        auto result = std::vector<const Issue*> {};
        for( const auto& issue : issues ) if( issue.conflict ) result.push_back( &issue );
        return result;
    }
    std::vector<const Issue*> Alignment::warnings() const
    {
        auto result = std::vector<const Issue*> {};
        for( const auto& issue : issues ) if( !issue.conflict ) result.push_back( &issue );
        return result;
    }
    bool Alignment::is_resolved() const
    {
        return this->conflicts().empty();
    }

    std::vector<uint32_t> Alignment::unassigned() const
    {
        auto used = std::vector<bool>( source_channels.size(), false );
        for( const auto index : source_indices )
        {
            if( index >= 0 )
            {
                used[static_cast<size_t>( index )] = true;
            }
        }
        auto result = std::vector<uint32_t> {};
        for( uint32_t i = 0; i < used.size(); ++i )
        {
            if( !used[i] )
            {
                result.push_back( i );
            }
        }
        return result;
    }
    QStringList Alignment::missing() const
    {
        auto result = QStringList {};
        for( size_t i = 0; i < project_channels.size(); ++i )
        {
            if( source_indices[i] < 0 )
            {
                result.append( project_channels[i].name );
            }
        }
        return result;
    }
    uint32_t Alignment::new_channel_count() const
    {
        return static_cast<uint32_t>( std::count( previous_indices.begin(), previous_indices.end(), -1 ) );
    }

    void Alignment::assign( uint32_t project_index, std::optional<uint32_t> source_index )
    {
        if( project_index >= project_channels.size() )
        {
            return;
        }
        if( source_index )
        {
            for( auto& index : source_indices )
            {
                if( index == static_cast<int32_t>( *source_index ) )
                {
                    index = -1;
                }
            }
            auto& target = project_channels[project_index];
            const auto& source = source_channels[*source_index];
            if( !target.aliases.contains( source.name ) )
            {
                target.aliases.append( source.name );
            }
            if( !target.position )
            {
                target.position = source.effective_position();
            }
            std::erase_if( issues, [&] ( const Issue& issue ) { return issue.channel == *source_index; } );
        }
        source_indices[project_index] = source_index ? static_cast<int32_t>( *source_index ) : -1;
        rules[project_index] = source_index ? Rule::eManual : Rule::eNone;

        // Rules of cells that lost their channel
        for( size_t i = 0; i < project_channels.size(); ++i )
        {
            if( source_indices[i] < 0 )
            {
                rules[i] = Rule::eNone;
            }
        }
        this->prune_new_without_source();
    }

    uint32_t Alignment::add_as_new( uint32_t source_index )
    {
        const auto& source = source_channels[source_index];
        project_channels.push_back( ProjectChannel { source.name, source.effective_position(), QStringList { source.name } } );
        source_indices.push_back( -1 );
        rules.push_back( Rule::eNone );
        previous_indices.push_back( -1 );

        const auto project_index = static_cast<uint32_t>( project_channels.size() - 1 );
        this->assign( project_index, source_index );

        // assign() may have pruned other channels and moved this one
        for( uint32_t i = 0; i < project_channels.size(); ++i )
        {
            if( source_indices[i] == static_cast<int32_t>( source_index ) )
            {
                return i;
            }
        }
        return project_index;
    }

    void Alignment::sort_by_position()
    {
        const auto all_positioned = std::all_of( project_channels.begin(), project_channels.end(), [] ( const ProjectChannel& channel )
        {
            return channel.position.has_value();
        } );
        if( !all_positioned )
        {
            return;
        }

        auto order = std::vector<uint32_t>( project_channels.size() );
        std::iota( order.begin(), order.end(), 0u );
        std::stable_sort( order.begin(), order.end(), [this] ( uint32_t a, uint32_t b )
        {
            return *project_channels[a].position < *project_channels[b].position;
        } );
        this->reorder( order );
    }

    void Alignment::prune_new_without_source()
    {
        auto order = std::vector<uint32_t> {};
        for( uint32_t i = 0; i < project_channels.size(); ++i )
        {
            if( previous_indices[i] >= 0 || source_indices[i] >= 0 )
            {
                order.push_back( i );
            }
        }
        if( order.size() != project_channels.size() )
        {
            this->reorder( order );
        }
    }

    void Alignment::reorder( const std::vector<uint32_t>& order )
    {
        auto new_index = std::unordered_map<uint32_t, uint32_t> {};
        for( uint32_t i = 0; i < order.size(); ++i )
        {
            new_index[order[i]] = i;
        }

        auto channels = std::vector<ProjectChannel> {};
        auto sources = std::vector<int32_t> {};
        auto new_rules = std::vector<Rule> {};
        auto previous = std::vector<int32_t> {};
        for( const auto old : order )
        {
            channels.push_back( project_channels[old] );
            sources.push_back( source_indices[old] );
            new_rules.push_back( rules[old] );
            previous.push_back( previous_indices[old] );
        }
        project_channels = std::move( channels );
        source_indices = std::move( sources );
        rules = std::move( new_rules );
        previous_indices = std::move( previous );

        for( auto& issue : issues )
        {
            auto candidates = std::vector<uint32_t> {};
            for( const auto candidate : issue.candidates )
            {
                if( const auto iterator = new_index.find( candidate ); iterator != new_index.end() )
                {
                    candidates.push_back( iterator->second );
                }
            }
            issue.candidates = std::move( candidates );
        }
    }

    // ----- align ----- //

    Alignment align( const std::vector<ProjectChannel>& project, const std::vector<SourceChannel>& source, const Options& options )
    {
        auto alignment = Alignment {};
        alignment.options = options;
        alignment.source_channels = source;

        // The first file of a technique defines its project channels
        if( project.empty() )
        {
            for( uint32_t c = 0; c < source.size(); ++c )
            {
                alignment.project_channels.push_back( ProjectChannel { source[c].name, source[c].effective_position(), QStringList { source[c].name } } );
                alignment.source_indices.push_back( static_cast<int32_t>( c ) );
                alignment.rules.push_back( Rule::eReference );
                alignment.previous_indices.push_back( -1 );
            }
            alignment.sort_by_position();
            return alignment;
        }

        alignment.project_channels = project;
        alignment.source_indices.assign( project.size(), -1 );
        alignment.rules.assign( project.size(), Rule::eNone );
        alignment.previous_indices.resize( project.size() );
        std::iota( alignment.previous_indices.begin(), alignment.previous_indices.end(), 0 );

        auto& channels = alignment.project_channels;
        auto parsed = std::vector<ParsedName> {};
        for( const auto& channel : source )
        {
            parsed.push_back( parse_name( channel.name ) );
        }

        auto assigned = std::map<uint32_t, uint32_t> {};   // source channel -> project channel
        auto taken = std::set<uint32_t> {};                // project channels filled for this sample
        auto conflicted = std::set<uint32_t> {};

        const auto run_stage = [&] ( Rule rule, const std::function<std::vector<uint32_t>( uint32_t )>& candidates_of )
        {
            const auto rule_text = rule_name( rule );
            auto proposals = std::map<uint32_t, std::vector<uint32_t>> {};
            for( uint32_t c = 0; c < source.size(); ++c )
            {
                if( assigned.contains( c ) || conflicted.contains( c ) )
                {
                    continue;
                }
                const auto every = candidates_of( c );
                auto free = std::vector<uint32_t> {};
                for( const auto p : every )
                {
                    if( !taken.contains( p ) )
                    {
                        free.push_back( p );
                    }
                }
                if( !free.empty() )
                {
                    proposals[c] = free;
                }
                else if( !every.empty() )
                {
                    auto owners = QStringList {};
                    for( const auto& [owner, p] : assigned )
                    {
                        if( std::find( every.begin(), every.end(), p ) != every.end() )
                        {
                            owners.append( "'" + source[owner].name + "'" );
                        }
                    }
                    alignment.issues.push_back( Issue { false, c, every,
                        QString { "'%1' matches %2 by %3, which is already matched to %4 in this file" }
                            .arg( source[c].name, quoted_names( channels, every ), rule_text, owners.join( ", " ) ) } );
                }
            }

            auto claims = std::map<uint32_t, std::vector<uint32_t>> {};
            for( const auto& [c, candidates] : proposals )
            {
                if( candidates.size() == 1 )
                {
                    claims[candidates.front()].push_back( c );
                }
            }

            for( const auto& [c, candidates] : proposals )
            {
                if( candidates.size() > 1 )
                {
                    conflicted.insert( c );
                    alignment.issues.push_back( Issue { true, c, candidates,
                        QString { "'%1' matches several project channels by %2: %3" }.arg( source[c].name, rule_text, quoted_names( channels, candidates ) ) } );
                }
                else if( claims[candidates.front()].size() > 1 )
                {
                    conflicted.insert( c );
                    auto rivals = QStringList {};
                    for( const auto other : claims[candidates.front()] )
                    {
                        if( other != c )
                        {
                            rivals.append( "'" + source[other].name + "'" );
                        }
                    }
                    alignment.issues.push_back( Issue { true, c, candidates,
                        QString { "'%1' and %2 all match %3 by %4" }.arg( source[c].name, rivals.join( ", " ), quoted_names( channels, candidates ), rule_text ) } );
                }
                else
                {
                    const auto p = candidates.front();
                    assigned[c] = p;
                    taken.insert( p );
                    alignment.source_indices[p] = static_cast<int32_t>( c );
                    alignment.rules[p] = rule;
                }
            }
        };

        // Stage 1: exact name, including names seen in earlier files
        auto by_name = std::unordered_map<std::string, std::vector<uint32_t>> {};
        auto by_key = std::unordered_map<std::string, std::vector<uint32_t>> {};
        for( uint32_t p = 0; p < channels.size(); ++p )
        {
            auto names = channels[p].aliases;
            if( !names.contains( channels[p].name ) )
            {
                names.append( channels[p].name );
            }
            for( const auto& name : names )
            {
                auto& list = by_name[name.toStdString()];
                if( std::find( list.begin(), list.end(), p ) == list.end() ) list.push_back( p );
            }
            for( const auto& key : channels[p].keys() )
            {
                auto& list = by_key[key.toStdString()];
                if( std::find( list.begin(), list.end(), p ) == list.end() ) list.push_back( p );
            }
        }

        run_stage( Rule::eExact, [&] ( uint32_t c )
        {
            const auto iterator = by_name.find( source[c].name.toStdString() );
            return iterator == by_name.end() ? std::vector<uint32_t> {} : iterator->second;
        } );

        // Stage 2: normalised name
        run_stage( Rule::eNormalized, [&] ( uint32_t c )
        {
            if( !parsed[c].key )
            {
                return std::vector<uint32_t> {};
            }
            const auto iterator = by_key.find( parsed[c].key->toStdString() );
            return iterator == by_key.end() ? std::vector<uint32_t> {} : iterator->second;
        } );

        // Stage 3: position, for channels without a named identity on at least one side
        run_stage( Rule::ePosition, [&] ( uint32_t c )
        {
            auto result = std::vector<uint32_t> {};
            const auto position = source[c].effective_position();
            if( !position )
            {
                return result;
            }
            for( uint32_t p = 0; p < channels.size(); ++p )
            {
                const auto& channel = channels[p];
                if( !channel.position || !options.within( *position, *channel.position ) )
                {
                    continue;
                }
                if( options.match_named_by_position || !parsed[c].key || !channel.has_named_identity() )
                {
                    result.push_back( p );
                }
                else if( !taken.contains( p ) )
                {
                    alignment.issues.push_back( Issue { false, c, { p },
                        QString { "'%1' is close in position to '%2' (%3 vs %4) but the names differ; not matched" }
                            .arg( source[c].name, channel.name, format_number( *position ), format_number( *channel.position ) ) } );
                }
            }
            return result;
        } );

        // Name matches whose positions disagree are kept, but reported
        for( const auto& [c, p] : assigned )
        {
            const auto position = source[c].effective_position();
            const auto rule = alignment.rules[p];
            if( ( rule == Rule::eExact || rule == Rule::eNormalized ) && position && channels[p].position && !options.within( *position, *channels[p].position ) )
            {
                alignment.issues.push_back( Issue { false, c, { p },
                    QString { "'%1' matched '%2' by name, but positions differ (%3 vs %4)" }
                        .arg( source[c].name, channels[p].name, format_number( *position ), format_number( *channels[p].position ) ) } );
            }
        }

        // Remember the names under which project channels were matched, for later files
        for( const auto& [c, p] : assigned )
        {
            if( !channels[p].aliases.contains( source[c].name ) )
            {
                channels[p].aliases.append( source[c].name );
            }
            if( !channels[p].position )
            {
                channels[p].position = source[c].effective_position();
            }
        }

        // Everything else becomes a new project channel, unless it is in conflict
        for( uint32_t c = 0; c < source.size(); ++c )
        {
            if( assigned.contains( c ) || conflicted.contains( c ) )
            {
                continue;
            }
            channels.push_back( ProjectChannel { source[c].name, source[c].effective_position(), QStringList { source[c].name } } );
            alignment.source_indices.push_back( static_cast<int32_t>( c ) );
            alignment.rules.push_back( Rule::eNew );
            alignment.previous_indices.push_back( -1 );
        }

        alignment.sort_by_position();
        return alignment;
    }
}
