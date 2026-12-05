#include "embedding_creator.hpp"
#include "settings.hpp"

#include "database.hpp"
#include "embedding.hpp"
#include "embedding_pipeline.hpp"
#include "feature.hpp"
#include "python.hpp"
#include "sample_layout.hpp"
#include "segment_selector.hpp"

#include <cstring>

#include <qcombobox.h>
#include <qfiledialog.h>
#include <qformlayout.h>
#include <qgridlayout.h>
#include <qlabel.h>
#include <qlayout.h>
#include <qlistwidget.h>
#include <qmessagebox.h>
#include <qpushbutton.h>
#include <qspinbox.h>
#include <qstackedwidget.h>
#include <qtoolbutton.h>

// ----- EmbeddingCreator ----- //

std::vector<std::unique_ptr<Database>>* EmbeddingCreator::database_registry = nullptr;

std::filesystem::path EmbeddingCreator::execute()
{
    auto embedding_creator = EmbeddingCreator {};
    if( embedding_creator.exec() == QDialog::Accepted )
    {
        return embedding_creator.filepath();
    }
    return std::filesystem::path {};
}

EmbeddingCreator::EmbeddingCreator() : QDialog {}
{
    const auto segmentation = EmbeddingCreator::database_registry->front()->segmentation();

    this->setWindowTitle( "Create Embedding..." );
    this->setStyleSheet( "QPushButton { padding: 2px 5px 2px 5px; }" );

    // Initialize general properties
    auto segment_selector = new SegmentSelector { segmentation };

    auto logtransform = new QComboBox {};
    logtransform->setToolTip( "Apply log(1 + x) transform before normalization" );
    logtransform->addItem( "Disabled", false );
    logtransform->addItem( "Enabled", true );

    auto logtransform_negative_values = new QComboBox {};
    logtransform_negative_values->setToolTip( "How to handle negative values when applying log-transform" );
    logtransform_negative_values->addItem( "Clamp to Zero" );

    auto normalization = new QComboBox {};
    normalization->addItem( "Z-score" );
    normalization->addItem( "Min-Max" );
    normalization->addItem( "None" );

    auto normalization_per_channel = new QComboBox {};
    normalization_per_channel->addItem( "Disabled", false );
    normalization_per_channel->addItem( "Enabled", true );

    // Several samples (plan Phase 4): which samples the embedding is trained on, which are placed
    // into it afterwards, and whose statistics normalise each sample
    const auto sample_layout = EmbeddingCreator::database_registry->front()->sample_layout();
    const auto has_samples = sample_layout && sample_layout->sample_count() > 1 && sample_layout->element_count() == segmentation->element_count();

    const auto make_sample_list = [&sample_layout] ( bool check_visible )
    {
        auto list = new QListWidget {};
        list->setSelectionMode( QAbstractItemView::NoSelection );
        list->setMaximumHeight( 90 );
        for( const auto& sample : sample_layout ? sample_layout->samples() : std::vector<SampleLayout::Sample> {} )
        {
            auto item = new QListWidgetItem { sample.visible ? sample.name : sample.name + " (hidden)" };
            item->setFlags( item->flags() | Qt::ItemIsUserCheckable );
            item->setCheckState( check_visible && sample.visible ? Qt::Checked : Qt::Unchecked );
            list->addItem( item );
        }
        return list;
    };
    auto training_samples = make_sample_list( true );
    auto projection_samples = make_sample_list( false );
    projection_samples->setToolTip( "Samples placed into the embedding without changing it. A sample also trained on contributes its other pixels." );

    auto projected_pixels = new QComboBox {};
    projected_pixels->addItem( "All Pixels", false );
    projected_pixels->addItem( "Same Filter as Training", true );
    projected_pixels->setToolTip( "Which pixels of the projected samples are placed into the embedding" );

    auto statistics_scope = new QComboBox {};
    statistics_scope->addItem( "Training Pixels", "training" );
    statistics_scope->addItem( "Each Sample Separately", "per_sample" );
    statistics_scope->setToolTip( "Normalization statistics: from the training pixels for all samples, or from each sample's own pixels (removes intensity differences between samples)" );

    auto filepath_label = new QLabel {};
    filepath_label->setSizePolicy( QSizePolicy::Expanding, QSizePolicy::Fixed );
    filepath_label->setTextInteractionFlags( Qt::TextSelectableByMouse );
    filepath_label->setStyleSheet( "QLabel { background: #fafafa; border-radius: 3px; }" );
    filepath_label->setMaximumWidth( 300 );
    filepath_label->setContentsMargins( 5, 3, 5, 3 );

    auto filepath_button = new QToolButton {};
    filepath_button->setIcon( QIcon { ":/edit.svg" } );
    filepath_button->setCursor( Qt::ArrowCursor );

    auto filepath_layout = new QHBoxLayout {};
    filepath_layout->setContentsMargins( 0, 0, 0, 0 );
    filepath_layout->setSpacing( 10 );
    filepath_layout->addWidget( filepath_label, 1 );
    filepath_layout->addWidget( filepath_button );

    auto export_model = new QComboBox {};
    export_model->addItem( "No" );
    export_model->addItem( "Yes" );

    auto algorithm = new QComboBox {};
    algorithm->addItem( "PCA" );
    algorithm->addItem( "UMAP" );
    algorithm->addItem( "t-SNE" );

    // Initialize PCA properties
    auto pca_random_state = new QSpinBox {};
    pca_random_state->setRange( std::numeric_limits<int>::lowest(), std::numeric_limits<int>::max() );
    pca_random_state->setValue( 42 );

    auto pca_widget = new QWidget {};
    auto pca_layout = new QFormLayout { pca_widget };
    pca_layout->setContentsMargins( 0, 0, 0, 0 );
    pca_layout->addRow( "Random State", pca_random_state );

    // Initialize UMAP properties
    auto umap_preprocessing = new QComboBox {};
    umap_preprocessing->addItem( "Disabled", 0 );
    for( int i = 2; i <= 50; ++i )
    {
        umap_preprocessing->addItem( "PCA (" + QString::number( i ) + " components)", i );
    }

    auto umap_neighbors = new QSpinBox {};
    umap_neighbors->setRange( 2, static_cast<int>( segmentation->element_count() - 1 ) );
    umap_neighbors->setValue( 15 );

    auto umap_minimum_distance = new QDoubleSpinBox {};
    umap_minimum_distance->setRange( 0.0, 1.0 );
    umap_minimum_distance->setSingleStep( 0.01 );
    umap_minimum_distance->setValue( 0.1 );

    auto umap_metric = new QComboBox {};
    umap_metric->addItem( "Euclidean" );
    umap_metric->addItem( "Cosine" );

    auto umap_initialization = new QComboBox {};
    umap_initialization->addItem( "Spectral" );
    umap_initialization->addItem( "Random" );
    umap_initialization->addItem( "PCA" );

    auto umap_random_state_enabled = new QComboBox {};
    umap_random_state_enabled->addItem( "Disabled", false );
    umap_random_state_enabled->addItem( "Enabled", true );
    umap_random_state_enabled->setCurrentIndex( 1 );

    auto umap_random_state = new QSpinBox {};
    umap_random_state->setRange( std::numeric_limits<int>::lowest(), std::numeric_limits<int>::max() );
    umap_random_state->setValue( 42 );

    auto umap_subsampling = new QDoubleSpinBox {};
    umap_subsampling->setRange( 0.01, 1.0 );
    umap_subsampling->setSingleStep( 0.01 );
    umap_subsampling->setValue( 1.0 );

    auto umap_fit_maximum = new QSpinBox {};
    umap_fit_maximum->setRange( 0, std::numeric_limits<int>::max() );
    umap_fit_maximum->setSingleStep( 50'000 );
    umap_fit_maximum->setValue( 200'000 );
    umap_fit_maximum->setSpecialValueText( "No Limit" );
    umap_fit_maximum->setToolTip( "UMAP is fitted on at most this many pixels (a random subset); the others are placed into the fitted embedding" );

    //auto umap_batchsize = new QSpinBox {};
    //umap_batchsize->setRange( 1, static_cast<int>( segmentation->element_count() ) );
    //umap_batchsize->setValue( 100'000 );

    auto umap_widget = new QWidget {};
    auto umap_layout = new QFormLayout { umap_widget };
    umap_layout->setContentsMargins( 0, 0, 0, 0 );
    umap_layout->addRow( "Preprocessing", umap_preprocessing );
    umap_layout->addRow( "Neighbors", umap_neighbors );
    umap_layout->addRow( "Minimum Distance", umap_minimum_distance );
    umap_layout->addRow( "Metric", umap_metric );
    umap_layout->addRow( "Initialization", umap_initialization );
    umap_layout->addRow( "Random State", umap_random_state_enabled );
    umap_layout->addRow( "", umap_random_state );
    umap_layout->addRow( "Subsampling", umap_subsampling );
    umap_layout->addRow( "Fit on at Most", umap_fit_maximum );
    //umap_layout->addRow( "Batchsize", umap_batchsize );

    QObject::connect( umap_random_state_enabled, &QComboBox::currentIndexChanged, [umap_random_state_enabled, umap_random_state]
    {
        const auto enabled = umap_random_state_enabled->currentData().toBool();
        umap_random_state->setEnabled( enabled );
    } );

    // Initialize t-SNE properties
    auto tsne_perplexity = new QDoubleSpinBox {};
    tsne_perplexity->setRange( 5.0, 50.0 );
    tsne_perplexity->setSingleStep( 0.1 );
    tsne_perplexity->setValue( 30.0 );

    auto tsne_random_state = new QSpinBox {};
    tsne_random_state->setRange( std::numeric_limits<int>::lowest(), std::numeric_limits<int>::max() );
    tsne_random_state->setValue( 42 );

    auto tsne_widget = new QWidget {};
    auto tsne_layout = new QFormLayout { tsne_widget };
    tsne_layout->setContentsMargins( 0, 0, 0, 0 );
    tsne_layout->addRow( "Perplexity", tsne_perplexity );
    tsne_layout->addRow( "Random State", tsne_random_state );

    auto algorithm_properties = new QStackedWidget {};
    algorithm_properties->setContentsMargins( 20, 0, 0, 0 );
    algorithm_properties->addWidget( pca_widget );
    algorithm_properties->addWidget( umap_widget );
    algorithm_properties->addWidget( tsne_widget );

    auto button_create = new QPushButton { "Create" };

    auto layout = new QFormLayout { this };
    layout->addRow( "Filter", segment_selector );
    layout->addRow( "Train on", training_samples );
    layout->addRow( "Project", projection_samples );
    layout->addRow( "    Pixels", projected_pixels );

    struct DatasetWidgets
    {
        QListWidget* channels_list;
        QListWidget* features_list;
    };

    auto dataset_selector   = new QComboBox {};
    auto dataset_properties = new QStackedWidget {};
    auto dataset_widgets    = std::vector<DatasetWidgets> {};

    for( size_t database_index = 0; database_index < EmbeddingCreator::database_registry->size(); ++database_index )
    {
        const auto& database    = EmbeddingCreator::database_registry->at( database_index );
        const auto dataset      = database->dataset();
        const auto features     = database->features();

        auto channels_list = new QListWidget {};
        channels_list->setSelectionMode( QAbstractItemView::MultiSelection );
        for( uint32_t channel_index = 0; channel_index < dataset->channel_count(); ++channel_index )
            channels_list->addItem( "Channel " + dataset->channel_identifier( channel_index ) );

        if( database.get() == EmbeddingCreator::database_registry->front().get() )
        {
            channels_list->selectAll();
        }

        auto channels_select_all = new QPushButton { "Select All" };
        auto channels_deselect_all = new QPushButton { "Deselect All" };
        auto channels_select_from_features = new QPushButton { "Select from Features" };

        auto channels_save = new QToolButton {};
        channels_save->setIcon( QIcon { ":/save.svg" } );

        auto channels_open = new QToolButton {};
        channels_open->setIcon( QIcon { ":/fileopen.svg" } );

        auto channels_select_layout = new QHBoxLayout {};
        channels_select_layout->setContentsMargins( 0, 0, 0, 0 );
        channels_select_layout->setSpacing( 5 );
        channels_select_layout->addWidget( channels_select_all );
        channels_select_layout->addWidget( channels_deselect_all );
        channels_select_layout->addWidget( channels_select_from_features );
        channels_select_layout->addWidget( channels_save );
        channels_select_layout->addWidget( channels_open );

        auto features_list = new QListWidget {};
        features_list->setSelectionMode( QAbstractItemView::MultiSelection );
        for( qsizetype feature_index = 0; feature_index < features->object_count(); ++feature_index )
            features_list->addItem( features->object( feature_index )->identifier() );

        // Initialize outside widgets

        dataset_selector->addItem( "[" + QString::number( database_index + 1 ) + "] " + dataset->identifier() );

        if( EmbeddingCreator::database_registry->size() == 1 )
        {
            layout->addRow( "Channels", channels_list );
            layout->addRow( "", channels_select_layout );
            layout->addRow( "Features", features_list );

            dataset_widgets.push_back( { channels_list, features_list } );
        }
        else
        {
            auto layout = new QFormLayout {};
            layout->setContentsMargins( 0, 0, 0, 0 );
            layout->addRow( "Channels", channels_list );
            layout->addRow( "", channels_select_layout );
            layout->addRow( "Features", features_list );

            auto container = new QWidget {};
            container->setLayout( layout );
            dataset_properties->addWidget( container );
            dataset_widgets.push_back( { channels_list, features_list } );
        }

        QObject::connect( channels_select_all, &QPushButton::clicked, channels_list, &QListWidget::selectAll );
        QObject::connect( channels_deselect_all, &QPushButton::clicked, channels_list, &QListWidget::clearSelection );
        QObject::connect( channels_select_from_features, &QPushButton::clicked, [&database, channels_list]
        {
            channels_list->clearSelection();
            for( const auto object : *database->features() ) if( auto feature = object.objectCast<DatasetChannelsFeature>() )
            {
                const auto channel_range = feature->channel_range();
                for( uint32_t channel_index = channel_range.x; channel_index <= channel_range.y; ++channel_index )
                {
                    if( auto item = channels_list->item( static_cast<int>( channel_index ) ) )
                    {
                        item->setSelected( true );
                    }
                }
            }
        } );
        QObject::connect( channels_save, &QToolButton::clicked, [channels_list]
        {
            const auto filters = QStringList { "*.txt" };
            const auto filters_string = filters.join( ";;" );
            auto selected_filter = QString { "*.txt" };
            auto filepath = QFileDialog::getSaveFileName( nullptr, "Choose Filepath...", "", filters_string, &selected_filter );
            if( !filepath.isEmpty() )
            {
                auto file = QFile { filepath };
                if( file.open( QIODevice::WriteOnly | QIODevice::Text ) )
                {
                    auto stream = QTextStream { &file };
                    stream << "channel_count: " << channels_list->count() << "\n";
                    for( uint32_t i = 0; i < static_cast<uint32_t>( channels_list->count() ); ++i )
                    {
                        const auto item = channels_list->item( static_cast<int>( i ) );
                        stream << i << "\t" << item->text() << "\t" << item->isSelected() << "\n";
                    }
                }
            }
        } );
        QObject::connect( channels_open, &QToolButton::clicked, [channels_list]
        {
            const auto filters = QStringList { "*.txt" };
            const auto filters_string = filters.join( ";;" );
            auto selected_filter = QString { "*.txt" };
            auto filepath = QFileDialog::getOpenFileName( nullptr, "Choose Filepath...", "", filters_string, &selected_filter );
            if( !filepath.isEmpty() )
            {
                auto file = QFile { filepath };
                if( file.open( QIODevice::ReadOnly | QIODevice::Text ) )
                {
                    auto stream = QTextStream { &file };
                    auto line = QString {};
                    line = stream.readLine();

                    const auto channel_count = line.split( " " ).back().toUInt();
                    if( channel_count != static_cast<uint32_t>( channels_list->count() ) )
                    {
                        QMessageBox::warning( nullptr, "Open Channels...", "The channel count in the file does not match the current dataset" );
                        return;
                    }

                    for( uint32_t i = 0; i < static_cast<uint32_t>( channels_list->count() ); ++i )
                    {
                        line = stream.readLine();
                        const auto parts = line.split( "\t" );
                        if( parts.size() == 3 )
                        {
                            const auto index = parts[0].toUInt();
                            const auto selected = parts[2].toUInt();
                            if( index < static_cast<uint32_t>( channels_list->count() ) )
                            {
                                const auto item = channels_list->item( static_cast<int>( index ) );
                                item->setSelected( selected != 0 );
                            }
                        }
                    }
                }
            }
        } );
    }

    if( EmbeddingCreator::database_registry->size() > 1 )
    {
        layout->addRow( "", dataset_selector );
        layout->addRow( dataset_properties );

        QObject::connect( dataset_selector, &QComboBox::currentIndexChanged, dataset_properties, &QStackedWidget::setCurrentIndex );
    }

    layout->addRow( "Log-Transform", logtransform );
    layout->addRow( "    Negative Values", logtransform_negative_values );
    layout->addRow( "Normalization", normalization );
    layout->addRow( "    per Channel", normalization_per_channel );
    layout->addRow( "    Statistics", statistics_scope );

    // The sample rows only mean something with several samples
    for( const auto widget : std::initializer_list<QWidget*> { training_samples, projection_samples, projected_pixels, statistics_scope } )
    {
        layout->setRowVisible( widget, has_samples );
    }
    layout->addRow( "Filepath", filepath_layout );
    layout->addRow( "Export Model", export_model );
    layout->addRow( "Algorithm", algorithm );
    layout->addRow( algorithm_properties );
    layout->addRow( button_create );

    QObject::connect( algorithm, &QComboBox::currentIndexChanged, algorithm_properties, &QStackedWidget::setCurrentIndex );
    QObject::connect( filepath_button, &QToolButton::clicked, [filepath_label]
    {
        const auto filters = QStringList { "*.csv", "*.mia" };
        const auto filters_string = filters.join( ";;" );
        auto selected_filter = QString { "*.mia" };
        auto filepath = QFileDialog::getSaveFileName( nullptr, "Choose Filepath...", "", filters_string, &selected_filter );

        filepath_label->setText( filepath );
    } );

    QObject::connect( button_create, &QPushButton::clicked, [=] ()
    {
        if( filepath_label->text().isEmpty() )
        {
            QMessageBox::warning( this, "Create Embedding...", "Please select a valid filepath" );
            return;
        }

        const auto filepath = std::filesystem::path { filepath_label->text().toStdWString() };
        const auto extension = filepath.extension();
        if( extension != ".csv" && extension != ".mia" )
        {
            QMessageBox::warning( this, "Create Embedding...", "Please choose a .mia or .csv file." );
            return;
        }
        if( extension == ".csv" && export_model->currentText() == "Yes" )
        {
            QMessageBox::warning( this, "Create Embedding...", "Exporting the model is not supported for CSV format. Please select MIA format or disable model export." );
            return;
        }

        // Input blocks: the selected channels and features of each technique
        auto blocks = std::vector<embedding_pipeline::Block> {};
        auto block_labels = std::vector<QString> {};
        for( size_t database_index = 0; database_index < EmbeddingCreator::database_registry->size(); ++database_index )
        {
            const auto& database = EmbeddingCreator::database_registry->at( database_index );
            const auto& widgets = dataset_widgets[database_index];
            const auto features = database->features();

            auto channels = std::vector<uint32_t> {};
            for( int row = 0; row < widgets.channels_list->count(); ++row )
            {
                if( widgets.channels_list->item( row )->isSelected() )
                {
                    channels.push_back( static_cast<uint32_t>( row ) );
                }
            }
            auto feature_list = std::vector<QSharedPointer<const Feature>> {};
            for( int row = 0; row < widgets.features_list->count(); ++row )
            {
                if( widgets.features_list->item( row )->isSelected() )
                {
                    feature_list.push_back( features->object( row ) );
                }
            }

            const auto label = dataset_selector->itemText( static_cast<int>( database_index ) );
            if( !channels.empty() )
            {
                blocks.push_back( embedding_pipeline::Block { database.get(), false, 100.0, std::move( channels ), {} } );
                block_labels.push_back( label + " (channels)" );
            }
            if( !feature_list.empty() )
            {
                blocks.push_back( embedding_pipeline::Block { database.get(), true, 100.0, {}, std::move( feature_list ) } );
                block_labels.push_back( label + " (features)" );
            }
        }

        if( blocks.empty() )
        {
            QMessageBox::warning( this, "Create Embedding...", "Please select at least one channel or feature from at least one dataset." );
            return;
        }

        // Weights of several blocks, as percentages of the whole
        if( blocks.size() > 1 && normalization->currentText() != "None" )
        {
            auto weight_spinboxes = std::vector<QSpinBox*> {};
            auto percentage_labels = std::vector<QLabel*> {};

            const auto update_percentages = [&weight_spinboxes, &percentage_labels]
            {
                auto weight_total = 0;
                for( const auto spinbox : weight_spinboxes )
                {
                    weight_total += spinbox->value();
                }
                for( size_t i = 0; i < weight_spinboxes.size(); ++i )
                {
                    const auto percentage = weight_total == 0 ? 0.0 : static_cast<double>( weight_spinboxes[i]->value() ) / weight_total * 100.0;
                    percentage_labels[i]->setText( QString::fromStdString( std::format( "{:.1f} %", percentage ) ) );
                }
            };

            auto grid = new QGridLayout {};
            grid->setContentsMargins( 0, 0, 0, 0 );
            grid->setHorizontalSpacing( 10 );
            grid->setVerticalSpacing( 5 );
            for( size_t i = 0; i < blocks.size(); ++i )
            {
                auto weight = new QSpinBox {};
                weight->setRange( 0, 1000 );
                weight->setValue( 100 );
                auto percentage = new QLabel {};
                grid->addWidget( new QLabel { block_labels[i] }, static_cast<int>( i ), 0 );
                grid->addWidget( weight, static_cast<int>( i ), 1 );
                grid->addWidget( percentage, static_cast<int>( i ), 2 );
                weight_spinboxes.push_back( weight );
                percentage_labels.push_back( percentage );
                QObject::connect( weight, &QSpinBox::valueChanged, update_percentages );
            }
            update_percentages();

            auto button_confirm = new QPushButton { "Confirm" };
            auto dialog = QDialog { this };
            dialog.setWindowTitle( "Modality Contributions" );
            auto dialog_layout = new QVBoxLayout { &dialog };
            dialog_layout->setContentsMargins( 10, 10, 10, 10 );
            dialog_layout->setSpacing( 20 );
            dialog_layout->addLayout( grid );
            dialog_layout->addStretch( 1 );
            dialog_layout->addWidget( button_confirm );
            QObject::connect( button_confirm, &QPushButton::clicked, &dialog, &QDialog::accept );

            if( dialog.exec() == QDialog::Rejected )
            {
                return;
            }

            auto weight_total = 0;
            for( size_t i = 0; i < blocks.size(); ++i )
            {
                blocks[i].weight = weight_spinboxes[i]->value();
                weight_total += weight_spinboxes[i]->value();
            }
            if( weight_total == 0 )
            {
                QMessageBox::warning( this, "Create Embedding...", "At least one weight must be above zero." );
                return;
            }
        }

        // Samples
        const auto checked_samples = [] ( QListWidget* list )
        {
            auto samples = std::vector<uint32_t> {};
            for( int row = 0; list && row < list->count(); ++row )
            {
                if( list->item( row )->checkState() == Qt::Checked )
                {
                    samples.push_back( static_cast<uint32_t>( row ) );
                }
            }
            return samples;
        };
        const auto training = has_samples ? checked_samples( training_samples ) : std::vector<uint32_t> {};
        const auto projection = has_samples ? checked_samples( projection_samples ) : std::vector<uint32_t> {};
        if( has_samples && training.empty() )
        {
            QMessageBox::warning( this, "Create Embedding...", "Please choose at least one sample to train on." );
            return;
        }
        if( algorithm->currentText() == "t-SNE" && !projection.empty() )
        {
            QMessageBox::warning( this, "Create Embedding...", "t-SNE cannot place new pixels into an embedding. Use PCA or UMAP to project samples." );
            return;
        }

        const auto sample_names = [&sample_layout] ( const std::vector<uint32_t>& samples )
        {
            auto names = py::list {};
            for( const auto sample_index : samples )
            {
                names.append( sample_layout->sample( sample_index ).name.toStdString() );
            }
            return names;
        };

        auto interpreter = py::interpreter {};
        auto embedding = QSharedPointer<Embedding> {};
        auto summary = QString {};
        try
        {
            auto module = embedding_pipeline::module();

            auto error = QString {};
            const auto inputs = embedding_pipeline::inputs( blocks, error );
            if( !inputs )
            {
                QMessageBox::critical( this, "Create Embedding...", error );
                return;
            }
            const auto sample_arguments = has_samples ? embedding_pipeline::sample_arguments( sample_layout.get(), segmentation->element_count() ) : py::dict {};
            const auto element_samples = sample_arguments.contains( "element_samples" ) ? py::object { sample_arguments["element_samples"] } : py::object { py::none {} };

            const auto segmentation_memoryview = py::memoryview::from_buffer(
                segmentation->segment_numbers().data(),
                { segmentation->element_count() },
                { sizeof( uint32_t ) }
            );
            const auto selected_segment = segment_selector->selected_segment();
            const auto segment_number = selected_segment ? static_cast<int32_t>( selected_segment->number() ) : -1;

            const auto select_rows = py::object { module.attr( "select_rows" ) };
            const auto training_rows = select_rows(
                segmentation->element_count(), segmentation_memoryview, segment_number, element_samples,
                has_samples ? py::object { py::cast( training ) } : py::object { py::none {} }
            );
            const auto projection_rows = projection.empty() ? py::object { py::none {} } : py::object { select_rows(
                segmentation->element_count(), segmentation_memoryview, projected_pixels->currentData().toBool() ? segment_number : -1, element_samples, py::cast( projection )
            ) };

            using namespace py::literals;
            const auto umap_random_state = umap_random_state_enabled->currentData().toBool() ? py::object { py::int_ { umap_random_state->value() } } : py::object { py::none {} };
            auto settings = py::dict {
                "algorithm"_a = algorithm->currentText().toStdString(),
                "log_transform"_a = logtransform->currentData().toBool(),
                "normalization"_a = normalization->currentText().toStdString(),
                "per_channel"_a = normalization_per_channel->currentData().toBool(),
                "scope"_a = has_samples ? statistics_scope->currentData().toString().toStdString() : std::string { "training" },

                "pca_random_state"_a = pca_random_state->value(),

                "umap_preprocessing"_a = umap_preprocessing->currentData().toInt(),
                "umap_neighbors"_a = static_cast<int>( umap_neighbors->value() ),
                "umap_minimum_distance"_a = umap_minimum_distance->value(),
                "umap_metric"_a = umap_metric->currentText().toLower().toStdString(),
                "umap_initialization"_a = umap_initialization->currentText().toLower().toStdString(),
                "umap_random_state"_a = umap_random_state,
                "umap_subsampling"_a = umap_subsampling->value(),
                "umap_fit_maximum"_a = umap_fit_maximum->value(),

                "tsne_perplexity"_a = tsne_perplexity->value(),
                "tsne_random_state"_a = tsne_random_state->value(),

                // Provenance only
                "training_filter"_a = selected_segment ? selected_segment->identifier().toStdString() : std::string { "None" },
                "training_samples"_a = sample_names( training ),
                "projected_samples"_a = sample_names( projection ),
                "projected_pixels"_a = projected_pixels->currentText().toStdString(),
                "mia_version"_a = std::string { config::application_version_string }
            };

            const auto result = module.attr( "create" )( inputs.value(), settings, training_rows, projection_rows, **sample_arguments );

            const auto indices_array = result["indices"].cast<py::array_t<uint32_t, py::array::c_style | py::array::forcecast>>();
            const auto coordinates_array = result["coordinates"].cast<py::array_t<float, py::array::c_style | py::array::forcecast>>();
            const auto layers_array = result["layers"].cast<py::array_t<uint8_t, py::array::c_style | py::array::forcecast>>();

            const auto count = static_cast<size_t>( indices_array.size() );
            auto indices = std::vector<uint32_t>( indices_array.data(), indices_array.data() + count );
            auto coordinates = std::vector<vec2<float>>( count );
            std::memcpy( coordinates.data(), coordinates_array.data(), count * sizeof( vec2<float> ) );
            auto layers = std::vector<uint8_t>( layers_array.data(), layers_array.data() + count );

            embedding = QSharedPointer<Embedding>::create( std::move( indices ), std::move( coordinates ), std::move( layers ) );
            embedding->update_model( result["model"] );
            embedding->update_description( QString::fromStdString( result["description"].cast<std::string>() ) );
            summary = QString::fromStdString( result["summary"].cast<std::string>() );
        }
        catch( const py::error_already_set& error )
        {
            const auto message = embedding_pipeline::error_message( error );
            Console::error( std::format( "Python error during embedding creation: {}", error.what() ) );
            QMessageBox::critical( this, "Create Embedding...", "The embedding could not be created.\n\n" + message );
            return;
        }
        catch( const std::exception& exception )
        {
            Console::error( std::format( "Error during embedding creation: {}", exception.what() ) );
            QMessageBox::critical( this, "Create Embedding...", "The embedding could not be created.\n\n" + QString::fromStdString( exception.what() ) );
            return;
        }

        if( const auto error = embedding->save( filepath, export_model->currentText() == "Yes" ) )
        {
            QMessageBox::critical( this, "Create Embedding...", "The embedding was created but could not be saved:\n\n" + *error );
        }

        Console::info( summary.toStdString() );
        _filepath = filepath;
        _model = embedding->model();
        _embedding = embedding;
        this->accept();
    } );

    DialogSettings::attach( *this, "embedding_creator" );
}

const std::filesystem::path& EmbeddingCreator::filepath() const noexcept
{
    return _filepath;
}
py::object EmbeddingCreator::model() const noexcept
{
    return _model;
}
QSharedPointer<Embedding> EmbeddingCreator::embedding() const noexcept
{
    return _embedding;
}