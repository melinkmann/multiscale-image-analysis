#pragma once
#include <filesystem>
#include <qdialog.h>
#include <qsharedpointer.h>

#include "python.hpp"

class Database;
class Embedding;

// Creates an embedding from channels and features of one or more techniques. With several
// samples (plan Phase 4) it is trained on some samples and can place ("project") others into it;
// see resources/python/mia_embedding.py for the computation.
class EmbeddingCreator : public QDialog
{
    Q_OBJECT
public:
    static std::vector<std::unique_ptr<Database>>* database_registry;

    static std::filesystem::path execute();

    EmbeddingCreator();

    const std::filesystem::path& filepath() const noexcept;
    py::object model() const noexcept;
    // The embedding created, with its model and description
    QSharedPointer<Embedding> embedding() const noexcept;

private:
    std::filesystem::path _filepath;
    py::object _model;
    QSharedPointer<Embedding> _embedding;
};
