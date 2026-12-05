#pragma once
#include "database.hpp"
#include "histogram.hpp"
#include "plotting_widget.hpp"

class HistogramViewer : public PlottingWidget
{
	Q_OBJECT
public:
	HistogramViewer( Database& database );

	QSharedPointer<const Feature> feature() const;
	void update_feature( QSharedPointer<const Feature> feature );

	uint32_t bincount() const noexcept;
	void update_bincount( uint32_t bincount );

	void paintEvent( QPaintEvent* event ) override;

	void mousePressEvent( QMouseEvent* event ) override;
	void mouseMoveEvent( QMouseEvent* event ) override;
	void leaveEvent( QEvent* event ) override;

private:
	void export_histograms() const;

	// Counts, or percent of the group's total
	double bin_value( uint32_t count, uint64_t total ) const;
	void update_yaxis();
	void update_display( bool outlines, bool percent );

	Database& _database;
	Histogram _histogram { 20 };
	StackedHistogram _segmentation_histogram { 20 };    // per group of the database's grouping

	bool _outlines = false;     // one outline per group instead of stacked bars
	bool _percent = false;      // percent of each group's pixels (implies outlines)

	QPointF _cursor_position;
};