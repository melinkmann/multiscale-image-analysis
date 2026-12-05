#pragma once
#include "python.hpp"

#include <memory>
#include <optional>
#include <vector>

#include <qsharedpointer.h>
#include <qstring.h>

class Database;
class Feature;
class SampleLayout;

// C++ side of the embedding pipeline (plan Phase 4). The computation lives in Python, in
// resources/python/mia_embedding.py (tested in prototypes/tests/test_mia_embedding.py); this
// loads that module and hands it the selected techniques' data without copying it.
//
// Every function needs the Python interpreter (a py::interpreter in scope) and may throw
// py::error_already_set; error_message() turns that into text for the user.
namespace embedding_pipeline
{
    // One input block: channels of a technique, or features of it
    struct Block
    {
        const Database* database = nullptr;
        bool features = false;      // false: channels
        double weight = 100.0;
        std::vector<uint32_t> channels;
        std::vector<QSharedPointer<const Feature>> feature_list;
    };

    // The module, loaded from the resources on first use and kept in sys.modules
    py::object module();

    // Input dicts for the module's functions. The data stays owned by the databases, so the
    // result must not outlive the call it is passed to. std::nullopt (and `error`) if a
    // dataset's values cannot be shared with Python.
    std::optional<py::list> inputs( const std::vector<Block>& blocks, QString& error );

    // The blocks a stored model was made from, found again among the open techniques by name.
    // std::nullopt (and `error`) if a technique, channel or feature is missing.
    std::optional<std::vector<Block>> resolve( py::handle model, const std::vector<std::unique_ptr<Database>>& databases, QString& error );

    // Keyword arguments element_samples, sample_ids and sample_names, from the layout (nothing
    // without a layout or if it does not fit the element count). Refers to the layout's data.
    py::dict sample_arguments( const SampleLayout* sample_layout, uint32_t element_count );

    // A Python exception's message, without the traceback
    QString error_message( const py::error_already_set& error );

    // Whether a model is a pipeline (not a model from an older MIA) and can place new pixels
    bool is_pipeline( py::handle model );
    bool can_project( py::handle model );

    // Settings and provenance of a model as JSON text
    QString describe( py::handle model );
}
