#pragma once
#include "json.hpp"

#include <filesystem>
#include <optional>
#include <string>
#include <vector>

class QDialog;
class QWidget;

// Settings store (plan section 4.5).
//
// One JSON file in the user's application-data folder keeps, per group (usually one dialog):
// - the values used last, filled in when the dialog opens again;
// - named presets, saved and loaded by the user;
// and, independent of groups, named methods that bundle the values of several groups.
//
//   {
//     "last":    { "<group>": { ... } },
//     "presets": { "<group>": { "<name>": { ... } } },
//     "methods": { "<name>": { "<group>": { ... }, ... } }
//   }
class Settings
{
public:
    static std::filesystem::path filepath();

    // Values used last for a group; an empty object if there are none.
    static nlohmann::json last( const std::string& group );
    static void update_last( const std::string& group, const nlohmann::json& values );

    static std::vector<std::string> preset_names( const std::string& group );
    static std::optional<nlohmann::json> preset( const std::string& group, const std::string& name );
    static void save_preset( const std::string& group, const std::string& name, const nlohmann::json& values );
    static void remove_preset( const std::string& group, const std::string& name );

    static std::vector<std::string> method_names();
    static std::optional<nlohmann::json> method( const std::string& name );
    static void save_method( const std::string& name, const nlohmann::json& method );
    static void remove_method( const std::string& name );

    // Single values outside of dialogs, for example the folder used last.
    static nlohmann::json value( const std::string& key, const nlohmann::json& fallback = {} );
    static void update_value( const std::string& key, const nlohmann::json& value );

private:
    Settings() = delete;

    static nlohmann::json& document();
    static void save();
};

// Reads and writes the input widgets of a dialog as JSON, so that dialogs need no code of their
// own for remembering values. Inputs are found through the dialog's form layouts and keyed by
// their row label; repeated labels get "#2", "#3", ... and unlabelled rows "row <n>". Inputs
// are combo boxes (by text), spin boxes, check boxes, radio buttons and line edits.
class DialogSettings
{
public:
    static nlohmann::json capture( const QWidget& dialog );
    static void apply( QWidget& dialog, const nlohmann::json& values );

    // Fills in the values used last for `group` and stores the dialog's values when it is
    // accepted. Adds a small "Presets" button to the dialog's layout if `presets_button` is set.
    static void attach( QDialog& dialog, const std::string& group, bool presets_button = true );
};
