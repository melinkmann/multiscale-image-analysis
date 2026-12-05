#include "sample_layout.hpp"

QRect SampleLayout::Sample::rectangle() const
{
    return QRect { static_cast<int>( x ), static_cast<int>( y ), static_cast<int>( width ), static_cast<int>( height ) };
}

vec2<uint32_t> SampleLayout::arrange( std::vector<Sample>& samples, uint32_t columns, uint32_t gap )
{
    if( samples.empty() )
    {
        return vec2<uint32_t> { 0, 0 };
    }

    if( columns == 0 )
    {
        columns = static_cast<uint32_t>( std::ceil( std::sqrt( static_cast<double>( samples.size() ) ) ) );
    }
    columns = std::clamp<uint32_t>( columns, 1, static_cast<uint32_t>( samples.size() ) );

    if( gap == 0 )
    {
        auto largest = uint32_t { 0 };
        for( const auto& sample : samples )
        {
            largest = std::max( { largest, sample.width, sample.height } );
        }
        // A single sample needs no gap; otherwise about 3 % of the largest side, at least 4 pixels
        gap = ( samples.size() > 1 ) ? std::max<uint32_t>( 4, largest / 32 ) : 0;
    }

    auto canvas_width = uint32_t { 0 };
    auto y = uint32_t { 0 };
    for( size_t row_start = 0; row_start < samples.size(); row_start += columns )
    {
        const auto row_end = std::min( samples.size(), row_start + columns );
        auto x = uint32_t { 0 };
        auto row_height = uint32_t { 0 };
        for( size_t i = row_start; i < row_end; ++i )
        {
            samples[i].x = x;
            samples[i].y = y;
            x += samples[i].width + ( i + 1 < row_end ? gap : 0 );
            row_height = std::max( row_height, samples[i].height );
        }
        canvas_width = std::max( canvas_width, x );
        y += row_height + ( row_end < samples.size() ? gap : 0 );
    }
    return vec2<uint32_t> { canvas_width, y };
}

uint32_t SampleLayout::canvas_width() const noexcept
{
    return _canvas_width;
}
uint32_t SampleLayout::canvas_height() const noexcept
{
    return _canvas_height;
}
uint32_t SampleLayout::element_count() const noexcept
{
    return _canvas_width * _canvas_height;
}

const std::vector<SampleLayout::Sample>& SampleLayout::samples() const noexcept
{
    return _samples;
}
uint32_t SampleLayout::sample_count() const noexcept
{
    return static_cast<uint32_t>( _samples.size() );
}
const SampleLayout::Sample& SampleLayout::sample( uint32_t sample_index ) const
{
    return _samples.at( sample_index );
}
std::optional<uint32_t> SampleLayout::sample_index_of_id( uint32_t id ) const
{
    for( uint32_t i = 0; i < _samples.size(); ++i )
    {
        if( _samples[i].id == id )
        {
            return i;
        }
    }
    return std::nullopt;
}

void SampleLayout::update_layout( uint32_t canvas_width, uint32_t canvas_height, std::vector<Sample> samples )
{
    _canvas_width = canvas_width;
    _canvas_height = canvas_height;
    _samples = std::move( samples );
    _element_samples.reset();
    emit layout_changed();
    emit samples_changed();
    emit visibility_changed();
}

void SampleLayout::update_name( uint32_t sample_index, const QString& name )
{
    if( sample_index < _samples.size() && _samples[sample_index].name != name )
    {
        _samples[sample_index].name = name;
        emit samples_changed();
    }
}
void SampleLayout::update_color( uint32_t sample_index, vec4<float> color )
{
    if( sample_index < _samples.size() && _samples[sample_index].color != color )
    {
        _samples[sample_index].color = color;
        emit samples_changed();
    }
}
void SampleLayout::update_visible( uint32_t sample_index, bool visible )
{
    if( sample_index < _samples.size() && _samples[sample_index].visible != visible )
    {
        _samples[sample_index].visible = visible;
        emit visibility_changed();
    }
}

int32_t SampleLayout::sample_index( uint32_t element_index ) const
{
    const auto& element_samples = this->element_samples();
    if( element_index >= element_samples.size() )
    {
        return -1;
    }
    return static_cast<int32_t>( element_samples[element_index] ) - 1;
}

const Array<uint16_t>& SampleLayout::element_samples() const
{
    if( !_element_samples )
    {
        _element_samples = this->compute_element_samples();
    }
    return *_element_samples;
}

bool SampleLayout::is_visible_element( uint32_t element_index ) const
{
    const auto sample_index = this->sample_index( element_index );
    return sample_index >= 0 && _samples[static_cast<size_t>( sample_index )].visible;
}
bool SampleLayout::has_hidden_samples() const
{
    return std::any_of( _samples.begin(), _samples.end(), [] ( const Sample& sample ) { return !sample.visible; } );
}

SampleLayout::VisibleElements SampleLayout::visible_elements( const SampleLayout* sample_layout, uint32_t element_count )
{
    auto visible_elements = VisibleElements {};
    if( !sample_layout || sample_layout->sample_count() == 0 || sample_layout->element_count() != element_count )
    {
        return visible_elements;
    }

    const auto has_gaps = std::any_of( sample_layout->element_samples().begin(), sample_layout->element_samples().end(), [] ( uint16_t sample ) { return sample == 0; } );
    if( !has_gaps && !sample_layout->has_hidden_samples() )
    {
        return visible_elements;
    }

    visible_elements._element_samples = &sample_layout->element_samples();
    visible_elements._visible.assign( sample_layout->sample_count() + 1, 0 );
    for( uint32_t sample_index = 0; sample_index < sample_layout->sample_count(); ++sample_index )
    {
        visible_elements._visible[sample_index + 1] = sample_layout->sample( sample_index ).visible ? 1 : 0;
    }
    return visible_elements;
}

Array<uint16_t> SampleLayout::compute_element_samples() const
{
    auto element_samples = Array<uint16_t> { this->element_count(), uint16_t { 0 } };
    for( uint32_t sample_index = 0; sample_index < _samples.size(); ++sample_index )
    {
        const auto& sample = _samples[sample_index];
        for( uint32_t y = 0; y < sample.height; ++y )
        {
            const auto row_start = static_cast<size_t>( sample.y + y ) * _canvas_width + sample.x;
            std::fill_n( element_samples.data() + row_start, sample.width, static_cast<uint16_t>( sample_index + 1 ) );
        }
    }
    return element_samples;
}
