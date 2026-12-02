import propagation_program;
import propagation_call;
import vork_constants;
import material;
#include "authored_segment.slang"
[shader("callable")] void path_material(inout PropagationCall call) {
    call.status=authored_segment(call.base,call.time,call.position,call.direction,
        call.escaped,call.previous_distance,call.distance,call.radiance);
}
