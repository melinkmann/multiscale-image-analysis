#pragma once
#include "utility.hpp"

#include <qobject.h>
#include <qrect.h>
#include <qstring.h>

// Where each sample sits on a project's canvas (plan section 4).
//
// All samples of a project share one canvas: they are placed side by side in a grid with gaps
// between them, and every technique stores its data for the whole canvas, pixel by pixel. So each
// technique looks like a single image to MIA's viewers, and one segmentation covers all samples.
// Canvas pixels outside every sample (the gaps) hold no data (NaN).
class SampleLayout : public QObject
{
    Q_OBJECT
public:
    struct Sample
    {
        uint32_t id = 0;            // stable over re-arrangements
        QString name;
        vec4<float> color { 1.0f, 1.0f, 1.0f, 1.0f };
        bool visible = true;
        uint32_t x = 0;             // top-left corner on the canvas
        uint32_t y = 0;
        uint32_t width = 0;
        uint32_t height = 0;
        uint32_t particles = 0;     // > 0: a particle list (no image), particle i at element i of the block

        QRect rectangle() const;
    };

    SampleLayout() = default;

    // Grid placement: `columns` samples per row (0 = automatic), `gap` pixels between them
    // (0 = automatic). Samples keep their order. Returns the canvas size.
    static vec2<uint32_t> arrange( std::vector<Sample>& samples, uint32_t columns = 0, uint32_t gap = 0 );

    uint32_t canvas_width() const noexcept;
    uint32_t canvas_height() const noexcept;
    uint32_t element_count() const noexcept;

    const std::vector<Sample>& samples() const noexcept;
    uint32_t sample_count() const noexcept;
    const Sample& sample( uint32_t sample_index ) const;
    std::optional<uint32_t> sample_index_of_id( uint32_t id ) const;

    // Replaces the whole layout (after samples were added, removed or re-arranged).
    void update_layout( uint32_t canvas_width, uint32_t canvas_height, std::vector<Sample> samples );

    void update_name( uint32_t sample_index, const QString& name );
    void update_color( uint32_t sample_index, vec4<float> color );
    void update_visible( uint32_t sample_index, bool visible );

    // Sample index of a canvas element, or -1 for the gaps between samples.
    int32_t sample_index( uint32_t element_index ) const;
    // Per canvas element: sample index + 1, 0 for gaps. Kept up to date.
    const Array<uint16_t>& element_samples() const;

    bool is_visible_element( uint32_t element_index ) const;
    bool has_hidden_samples() const;

    // For loops over all elements: whether an element lies in a visible sample. Made by
    // visible_elements() for a layout that may be null; without a layout (or one that does not
    // fit `element_count`) every element counts as visible.
    class VisibleElements
    {
    public:
        bool contains( uint32_t element_index ) const
        {
            return !_element_samples || _visible[( *_element_samples )[element_index]] != 0;
        }
        // False if every element is visible (no layout, no gaps, no hidden samples)
        bool filters() const noexcept
        {
            return _element_samples != nullptr;
        }

    private:
        friend class SampleLayout;
        const Array<uint16_t>* _element_samples = nullptr;
        std::vector<uint8_t> _visible;     // by sample index + 1; [0]: the gaps
    };
    static VisibleElements visible_elements( const SampleLayout* sample_layout, uint32_t element_count );

signals:
    void layout_changed() const;        // canvas size or sample positions
    void samples_changed() const;       // names or colours
    void visibility_changed() const;

private:
    Array<uint16_t> compute_element_samples() const;

    uint32_t _canvas_width = 0;
    uint32_t _canvas_height = 0;
    std::vector<Sample> _samples;
    mutable std::optional<Array<uint16_t>> _element_samples;
};
