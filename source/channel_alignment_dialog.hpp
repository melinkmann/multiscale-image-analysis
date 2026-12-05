#pragma once
#include "channel_alignment.hpp"

#include <qdialog.h>

class QCheckBox;
class QDoubleSpinBox;
class QLabel;
class QListWidget;
class QTableWidget;

// Review of a channel alignment (plan section 4.2): one row per project channel with the file's
// channel matched to it and the rule that matched it, the file's channels that are not used, and
// the conflicts and warnings. Rows can be corrected by hand; tolerances can be changed and the
// file matched again.
class ChannelAlignmentDialog : public QDialog
{
    Q_OBJECT
public:
    ChannelAlignmentDialog( std::vector<channel_alignment::ProjectChannel> project, channel_alignment::Alignment alignment, const QString& title );

    const channel_alignment::Alignment& alignment() const noexcept;

    // Whether the alignment needs a look: conflicts, warnings, new or missing channels. The
    // first file of a technique (empty project list) never does.
    static bool needs_review( const std::vector<channel_alignment::ProjectChannel>& project, const channel_alignment::Alignment& alignment );

    // Shows the dialog if the alignment needs review (or always). Returns the possibly corrected
    // alignment, or std::nullopt if the user cancelled.
    static std::optional<channel_alignment::Alignment> review(
        const std::vector<channel_alignment::ProjectChannel>& project,
        channel_alignment::Alignment alignment,
        const QString& title,
        bool always = false
    );

private:
    void rematch();
    void refresh();
    void edit_row( int row );
    QString source_label( uint32_t source_index ) const;

    std::vector<channel_alignment::ProjectChannel> _project;
    channel_alignment::Alignment _alignment;

    QLabel* _summary = nullptr;
    QTableWidget* _table = nullptr;
    QListWidget* _unassigned = nullptr;
    QListWidget* _issues = nullptr;
    QDoubleSpinBox* _absolute_tolerance = nullptr;
    QDoubleSpinBox* _relative_tolerance = nullptr;
    QCheckBox* _match_named_by_position = nullptr;
};
