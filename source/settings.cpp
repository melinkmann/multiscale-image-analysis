#include "settings.hpp"

#include "configuration.hpp"
#include "console.hpp"
#include "feature_selector.hpp"
#include "number_input.hpp"
#include "segment_selector.hpp"
#include "string_input.hpp"

#include <array>

#include <qabstractbutton.h>
#include <qboxlayout.h>
#include <qcheckbox.h>
#include <qcombobox.h>
#include <qdialog.h>
#include <qdir.h>
#include <qfile.h>
#include <qformlayout.h>
#include <qinputdialog.h>
#include <qlabel.h>
#include <qlineedit.h>
#include <qmenu.h>
#include <qmessagebox.h>
#include <qradiobutton.h>
#include <qsavefile.h>
#include <qspinbox.h>
#include <qstandardpaths.h>
#include <qtoolbutton.h>

#include <format>
#include <unordered_map>
#include <unordered_set>

// ----- Settings ----- //

std::filesystem::path Settings::filepath()
{
    // The application name contains a colon, which is not allowed in Windows paths, so the
    // folder is named after the application identifier instead.
    const auto base = QStandardPaths::writableLocation( QStandardPaths::GenericDataLocation );
    const auto directory = QDir { base }.filePath( config::application_identifier );
    return std::filesystem::path { directory.toStdWString() } / "settings.json";
}

nlohmann::json& Settings::document()
{
    static auto document = [] () -> nlohmann::json
    {
        auto file = QFile { QString::fromStdWString( Settings::filepath().wstring() ) };
        if( file.open( QFile::ReadOnly ) )
        {
            const auto text = file.readAll().toStdString();
            auto parsed = nlohmann::json::parse( text, nullptr, false );
            if( !parsed.is_discarded() && parsed.is_object() )
            {
                return parsed;
            }
            Console::warning( std::format( "Settings file '{}' is not valid JSON; starting with empty settings.", Settings::filepath().string() ) );
        }
        return nlohmann::json::object();
    }();
    return document;
}

void Settings::save()
{
    const auto path = Settings::filepath();
    auto ignored = std::error_code {};
    std::filesystem::create_directories( path.parent_path(), ignored );

    auto file = QSaveFile { QString::fromStdWString( path.wstring() ) };
    if( !file.open( QFile::WriteOnly ) )
    {
        Console::error( std::format( "Cannot write settings file '{}'.", path.string() ) );
        return;
    }
    const auto text = Settings::document().dump( 2 );
    file.write( text.data(), static_cast<qint64>( text.size() ) );
    if( !file.commit() )
    {
        Console::error( std::format( "Saving settings file '{}' failed.", path.string() ) );
    }
}

nlohmann::json Settings::last( const std::string& group )
{
    const auto& document = Settings::document();
    if( document.contains( "last" ) && document["last"].contains( group ) )
    {
        return document["last"][group];
    }
    return nlohmann::json::object();
}
void Settings::update_last( const std::string& group, const nlohmann::json& values )
{
    Settings::document()["last"][group] = values;
    Settings::save();
}

std::vector<std::string> Settings::preset_names( const std::string& group )
{
    auto names = std::vector<std::string> {};
    const auto& document = Settings::document();
    if( document.contains( "presets" ) && document["presets"].contains( group ) )
    {
        for( const auto& [name, values] : document["presets"][group].items() )
        {
            names.push_back( name );
        }
    }
    return names;
}
std::optional<nlohmann::json> Settings::preset( const std::string& group, const std::string& name )
{
    const auto& document = Settings::document();
    if( document.contains( "presets" ) && document["presets"].contains( group ) && document["presets"][group].contains( name ) )
    {
        return document["presets"][group][name];
    }
    return std::nullopt;
}
void Settings::save_preset( const std::string& group, const std::string& name, const nlohmann::json& values )
{
    Settings::document()["presets"][group][name] = values;
    Settings::save();
}
void Settings::remove_preset( const std::string& group, const std::string& name )
{
    auto& document = Settings::document();
    if( document.contains( "presets" ) && document["presets"].contains( group ) )
    {
        document["presets"][group].erase( name );
        Settings::save();
    }
}

std::vector<std::string> Settings::method_names()
{
    auto names = std::vector<std::string> {};
    const auto& document = Settings::document();
    if( document.contains( "methods" ) )
    {
        for( const auto& [name, method] : document["methods"].items() )
        {
            names.push_back( name );
        }
    }
    return names;
}
std::optional<nlohmann::json> Settings::method( const std::string& name )
{
    const auto& document = Settings::document();
    if( document.contains( "methods" ) && document["methods"].contains( name ) )
    {
        return document["methods"][name];
    }
    return std::nullopt;
}
void Settings::save_method( const std::string& name, const nlohmann::json& method )
{
    Settings::document()["methods"][name] = method;
    Settings::save();
}
void Settings::remove_method( const std::string& name )
{
    auto& document = Settings::document();
    if( document.contains( "methods" ) )
    {
        document["methods"].erase( name );
        Settings::save();
    }
}

namespace
{
    constexpr auto method_format = "mia-method";
    constexpr auto method_version = 1;

    // Values outside of dialogs that belong to a method
    constexpr std::array<const char*, 4> method_value_keys { "channel_alignment_options", "alignment_resampling", "plot_grouping", "histogram_display" };
}

nlohmann::json Settings::current_method()
{
    const auto& document = Settings::document();
    auto values = nlohmann::json::object();
    if( document.contains( "values" ) && document["values"].is_object() )
    {
        for( const auto key : method_value_keys )
        {
            if( document["values"].contains( key ) )
            {
                values[key] = document["values"][key];
            }
        }
    }

    auto method = nlohmann::json::object();
    method["format"] = method_format;
    method["version"] = method_version;
    method["application_version"] = config::application_version_string;
    method["dialogs"] = document.contains( "last" ) && document["last"].is_object() ? document["last"] : nlohmann::json::object();
    method["values"] = values;
    return method;
}
bool Settings::is_method( const nlohmann::json& method )
{
    return method.is_object() && method.contains( "format" ) && method["format"] == method_format && method.contains( "dialogs" ) && method["dialogs"].is_object();
}
bool Settings::apply_method( const nlohmann::json& method )
{
    if( !Settings::is_method( method ) )
    {
        return false;
    }

    auto& document = Settings::document();
    for( const auto& [group, values] : method["dialogs"].items() )
    {
        document["last"][group] = values;
    }
    if( method.contains( "values" ) && method["values"].is_object() )
    {
        for( const auto key : method_value_keys )
        {
            if( method["values"].contains( key ) )
            {
                document["values"][key] = method["values"][key];
            }
        }
    }
    Settings::save();
    return true;
}

nlohmann::json Settings::value( const std::string& key, const nlohmann::json& fallback )
{
    const auto& document = Settings::document();
    if( document.contains( "values" ) && document["values"].contains( key ) )
    {
        return document["values"][key];
    }
    return fallback;
}
void Settings::update_value( const std::string& key, const nlohmann::json& value )
{
    Settings::document()["values"][key] = value;
    Settings::save();
}

// ----- DialogSettings ----- //

namespace
{
    bool is_input( const QWidget* widget )
    {
        if( qobject_cast<const QComboBox*>( widget ) || qobject_cast<const QAbstractSpinBox*>( widget ) || qobject_cast<const QLineEdit*>( widget ) )
        {
            return true;
        }
        if( const auto button = qobject_cast<const QAbstractButton*>( widget ) )
        {
            return button->isCheckable();
        }
        return false;
    }

    // Inputs inside a form row, without descending into inputs (a spin box has a line edit
    // inside) or into widgets that have their own form layout (handled as rows of that layout).
    void collect_widget( QWidget* widget, std::vector<QWidget*>& inputs, bool top_level )
    {
        if( is_input( widget ) )
        {
            inputs.push_back( widget );
            return;
        }
        if( qobject_cast<NumberInput*>( widget ) || qobject_cast<StringInput*>( widget ) )
        {
            return;
        }
        // Segments and features differ between projects: a remembered "Filter" could silently
        // pick an unrelated segment of the same name
        if( qobject_cast<SegmentSelector*>( widget ) || qobject_cast<FeatureSelector*>( widget ) )
        {
            return;
        }
        if( !top_level && qobject_cast<QFormLayout*>( widget->layout() ) )
        {
            return;
        }
        for( auto child : widget->findChildren<QWidget*>( Qt::FindDirectChildrenOnly ) )
        {
            collect_widget( child, inputs, false );
        }
    }
    void collect_item( QLayoutItem* item, std::vector<QWidget*>& inputs )
    {
        if( !item )
        {
            return;
        }
        if( auto widget = item->widget() )
        {
            collect_widget( widget, inputs, false );
        }
        else if( auto layout = item->layout() )
        {
            for( int i = 0; i < layout->count(); ++i )
            {
                collect_item( layout->itemAt( i ), inputs );
            }
        }
    }

    // All inputs of a dialog with their keys, in a fixed order.
    std::vector<std::pair<std::string, QWidget*>> keyed_inputs( const QWidget& dialog )
    {
        auto result = std::vector<std::pair<std::string, QWidget*>> {};
        auto seen = std::unordered_set<QWidget*> {};
        auto label_counts = std::unordered_map<std::string, int> {};

        auto layouts = dialog.findChildren<QFormLayout*>();
        if( auto own = qobject_cast<QFormLayout*>( dialog.layout() ); own && !layouts.contains( own ) )
        {
            layouts.prepend( own );
        }

        auto row_counter = 0;
        for( auto layout : layouts )
        {
            for( int row = 0; row < layout->rowCount(); ++row )
            {
                ++row_counter;
                auto label = std::string {};
                if( auto label_item = layout->itemAt( row, QFormLayout::LabelRole ) )
                {
                    if( auto label_widget = qobject_cast<QLabel*>( label_item->widget() ) )
                    {
                        label = label_widget->text().remove( '&' ).trimmed().toStdString();
                    }
                }

                auto inputs = std::vector<QWidget*> {};
                collect_item( layout->itemAt( row, QFormLayout::FieldRole ), inputs );
                collect_item( layout->itemAt( row, QFormLayout::SpanningRole ), inputs );

                auto index_in_row = 0;
                for( auto input : inputs )
                {
                    if( seen.contains( input ) )
                    {
                        continue;
                    }
                    seen.insert( input );

                    auto key = label.empty() ? std::format( "row {}", row_counter ) : label;
                    if( index_in_row > 0 )
                    {
                        key += std::format( " [{}]", index_in_row + 1 );
                    }
                    ++index_in_row;

                    const auto count = ++label_counts[key];
                    if( count > 1 )
                    {
                        key += std::format( "#{}", count );
                    }
                    result.emplace_back( key, input );
                }
            }
        }
        return result;
    }
}

nlohmann::json DialogSettings::capture( const QWidget& dialog )
{
    auto values = nlohmann::json::object();
    for( const auto& [key, widget] : keyed_inputs( dialog ) )
    {
        if( const auto combobox = qobject_cast<QComboBox*>( widget ) )
        {
            values[key] = combobox->currentText().toStdString();
        }
        else if( const auto spinbox = qobject_cast<QSpinBox*>( widget ) )
        {
            values[key] = spinbox->value();
        }
        else if( const auto double_spinbox = qobject_cast<QDoubleSpinBox*>( widget ) )
        {
            values[key] = double_spinbox->value();
        }
        else if( const auto line_edit = qobject_cast<QLineEdit*>( widget ) )
        {
            values[key] = line_edit->text().toStdString();
        }
        else if( const auto button = qobject_cast<QAbstractButton*>( widget ) )
        {
            values[key] = button->isChecked();
        }
    }
    return values;
}

void DialogSettings::apply( QWidget& dialog, const nlohmann::json& values )
{
    if( !values.is_object() )
    {
        return;
    }

    // Applying a value can show or hide other rows (for example the options of the chosen
    // algorithm) but does not create inputs, so one pass is enough.
    for( const auto& [key, widget] : keyed_inputs( dialog ) )
    {
        if( !values.contains( key ) )
        {
            continue;
        }
        const auto& value = values[key];

        if( const auto combobox = qobject_cast<QComboBox*>( widget ); combobox && value.is_string() )
        {
            const auto index = combobox->findText( QString::fromStdString( value.get<std::string>() ) );
            if( index >= 0 )
            {
                combobox->setCurrentIndex( index );
            }
        }
        else if( const auto spinbox = qobject_cast<QSpinBox*>( widget ); spinbox && value.is_number() )
        {
            spinbox->setValue( value.get<int>() );
        }
        else if( const auto double_spinbox = qobject_cast<QDoubleSpinBox*>( widget ); double_spinbox && value.is_number() )
        {
            double_spinbox->setValue( value.get<double>() );
        }
        else if( const auto line_edit = qobject_cast<QLineEdit*>( widget ); line_edit && value.is_string() )
        {
            line_edit->setText( QString::fromStdString( value.get<std::string>() ) );
        }
        else if( const auto button = qobject_cast<QAbstractButton*>( widget ); button && value.is_boolean() )
        {
            button->setChecked( value.get<bool>() );
        }
    }
}

void DialogSettings::attach( QDialog& dialog, const std::string& group, bool presets_button )
{
    DialogSettings::apply( dialog, Settings::last( group ) );

    QObject::connect( &dialog, &QDialog::accepted, &dialog, [&dialog, group]
    {
        const auto values = DialogSettings::capture( dialog );
        Settings::update_last( group, values );
        if( DialogSettings::accepted )
        {
            DialogSettings::accepted( group, values );
        }
    } );

    if( !presets_button )
    {
        return;
    }

    auto button = new QToolButton {};
    button->setText( "Presets" );
    button->setToolTip( "Save the current values under a name, or fill in saved values" );
    button->setPopupMode( QToolButton::InstantPopup );

    auto menu = new QMenu { button };
    button->setMenu( menu );
    QObject::connect( menu, &QMenu::aboutToShow, menu, [menu, &dialog, group]
    {
        menu->clear();
        menu->addAction( "Save as...", [&dialog, group]
        {
            auto accepted = false;
            const auto name = QInputDialog::getText( &dialog, "Save Preset", "Name:", QLineEdit::Normal, "", &accepted ).trimmed();
            if( accepted && !name.isEmpty() )
            {
                Settings::save_preset( group, name.toStdString(), DialogSettings::capture( dialog ) );
            }
        } );

        const auto names = Settings::preset_names( group );
        if( !names.empty() )
        {
            menu->addSeparator();
            for( const auto& name : names )
            {
                menu->addAction( QString::fromStdString( name ), [&dialog, group, name]
                {
                    if( const auto values = Settings::preset( group, name ) )
                    {
                        DialogSettings::apply( dialog, *values );
                    }
                } );
            }

            auto remove_menu = menu->addMenu( "Delete" );
            for( const auto& name : names )
            {
                remove_menu->addAction( QString::fromStdString( name ), [&dialog, group, name]
                {
                    if( QMessageBox::question( &dialog, "Delete Preset", QString { "Delete the preset '%1'?" }.arg( QString::fromStdString( name ) ) ) == QMessageBox::Yes )
                    {
                        Settings::remove_preset( group, name );
                    }
                } );
            }
        }
    } );

    if( auto form = qobject_cast<QFormLayout*>( dialog.layout() ) )
    {
        form->addRow( button );
    }
    else if( auto box = qobject_cast<QBoxLayout*>( dialog.layout() ) )
    {
        box->addWidget( button, 0, Qt::AlignLeft );
    }
    else
    {
        delete button;
    }
}
