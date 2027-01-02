# SPDX-License-Identifier: GPL-3.0-or-later
"""Lower supported Blender material sockets to ordinary vork surface programs.

No shader-node interpreter runs in the renderer. Source sockets become typed
functions; images remain material inputs, and coordinates retain their footprint.
"""
import math
from string import Template
from pathlib import Path

from mathutils import Euler, Matrix, Vector

from . import numeric_nodes
from .geometry import uv_attribute
from .sockets import active_link, group_output, group_socket, scalar_weights, conversion, group_input, muted_input, ShaderMix


class UnsupportedMaterial(ValueError):
    pass


class InvalidMaterial(ValueError):
    """Malformed source graphs cannot be repaired by feature substitution."""
    pass


def finite_number(value):
    value = float(value)
    if not math.isfinite(value):
        raise UnsupportedMaterial('material contains a nonfinite value')
    return value


def width(socket):
    return 3 if socket.type in ('VECTOR', 'RGBA') else 1


def has_active_consumer(socket):
    return any(not link.is_muted and not link.to_socket.is_unavailable for link in socket.links)


def associated_image(image):
    """Color textures with coverage are stored associated before filtering."""
    return (image.alpha_mode in ('STRAIGHT', 'PREMUL')
            and not image.colorspace_settings.is_data and image.depth not in (8, 24, 48, 96))


def image_color_operation(node):
    if associated_image(node.image) and has_active_consumer(node.outputs['Alpha']):
        return 'unpremultiply'
    return None


def reroute_link(node):
    return active_link(node.inputs[0])


def metallic_endpoint(socket):
    if not active_link(socket) and socket.default_value in (0., 1.):
        return socket.default_value
    return None


def principled_distribution_issue(node, engine, metallic):
    if node.distribution not in ('GGX', 'MULTI_GGX'):
        return f'{node.distribution} Principled is not translated'
    if engine == 'CYCLES' and node.distribution == 'GGX' and metallic != 0.:
        return 'Cycles single-scatter GGX metal reflection is not represented'
    return None


PRINCIPLED_UNSUPPORTED = ('Anisotropic', 'Anisotropic Rotation', 'Diffuse Roughness', 'Thin Film Thickness')


def nonzero_input(socket):
    return active_link(socket) is not None or socket.default_value != 0.


def fallback_color(node):
    # Evaluated trees can mark hidden inputs available. Consult the source
    # interface for visibility but read values and links on the evaluated ID.
    original = node.id_data.original
    source = original.nodes.get(node.name) if original and original != node.id_data else node
    enabled = {s.identifier for s in source.inputs if s.enabled and not s.is_unavailable} if source else set()
    return next((s for s in node.inputs if s.name in ('Color', 'Base Color')
                 and s.identifier in enabled and s.enabled and not s.is_unavailable), None)


def solid_tint(color):
    # Glass and Refraction tint each crossing. OpenPBR takes the square
    # root of its full solid tint at each interface.
    return f'({color}*{color})'


def dielectric_reflection(color, roughness):
    """Match RGB normal-incidence reflectance with Fresnel and a tint."""
    return (f'float3 k=max({color},float3(0.));float p=max(k.x,max(k.y,k.z));'
            'float f0=min(p,.9999);float r=sqrt(f0);c.specular_ior=(1.+r)/(1.-r);'
            f'c.specular_weight=p>f0?p/f0:1.;c.specular_color=p>0.?k/p:float3(0.);c.specular_roughness={roughness};')


def convert(expression, source, destination, socket_type='RGBA'):
    op = conversion(source, destination, socket_type)
    if op == 'identity':
        return expression
    if op == 'splat':
        return f'float3({expression})'
    if op in ('mean', 'luminance'):
        weights = ','.join(map(str, scalar_weights(socket_type)))
        return f'dot({expression},float3({weights}))'
    raise UnsupportedMaterial(f'cannot convert {source} to {destination}')


PRINCIPLED_INPUTS = (
    ('Base Color', 'base_color', 3),
    ('Metallic', 'base_metalness', 1),
    ('Roughness', 'specular_roughness', 1),
    ('IOR', 'specular_ior', 1),
    ('Alpha', 'geometry_opacity', 1),
    ('Specular Tint', 'specular_color', 3),
    ('Transmission Weight', 'transmission_weight', 1),
    ('Coat Weight', 'coat_weight', 1),
    ('Coat Roughness', 'coat_roughness', 1),
    ('Coat IOR', 'coat_ior', 1),
    ('Coat Tint', 'coat_color', 3),
    ('Sheen Weight', 'fuzz_weight', 1),
    ('Sheen Roughness', 'fuzz_roughness', 1),
    ('Sheen Tint', 'fuzz_color', 3),
    ('Emission Color', 'emission_color', 3),
    ('Emission Strength', 'emission_luminance', 1),
)


PRELUDE = '''
Closure blender_empty_shader() {
    Closure c={};c.base_weight=0.;c.specular_weight=0.;c.geometry_opacity=1.;return c;
}

float3 blender_box_weights(float3 normal,float blend) {
    float3 w=abs(normal);
    if(blend==0.) {
        if(w.x>=w.y && w.x>=w.z) return float3(1,0,0);
        if(w.y>=w.z) return float3(0,1,0);
        return float3(0,0,1);
    }
    w/=max(w.x+w.y+w.z,1.e-20);
    float limit=(1.+blend)*.5;
    if(w.x>limit*(w.x+w.y) && w.x>limit*(w.x+w.z)) return float3(1,0,0);
    if(w.y>limit*(w.y+w.x) && w.y>limit*(w.y+w.z)) return float3(0,1,0);
    if(w.z>limit*(w.z+w.x) && w.z>limit*(w.z+w.y)) return float3(0,0,1);
    if(w.x<(1.-limit)*(w.y+w.z)) {
        float y=(w.y/(w.y+w.z)-(1.-limit))/blend;
        return float3(0,y,1.-y);
    }
    if(w.y<(1.-limit)*(w.x+w.z)) {
        float x=(w.x/(w.x+w.z)-(1.-limit))/blend;
        return float3(x,0,1.-x);
    }
    if(w.z<(1.-limit)*(w.x+w.y)) {
        float x=(w.x/(w.x+w.y)-(1.-limit))/blend;
        return float3(x,1.-x,0);
    }
    return ((2.-limit)*w+limit-1.)/(2.*limit-1.);
}
float2 blender_radial_uv(float3 p,bool sphere) {
    float3 d=2.*p-1.;
    float u=dot(d.xy,d.xy)>0.?0.5-atan2(d.x,d.y)/6.28318530718:0.;
    if(!sphere) return float2(u,1.-p.z);
    float r=length(d);
    return float2(u,r>0.?acos(clamp(d.z/r,-1.,1.))/3.14159265359:1.);
}
float2 blender_box_uv(float3 p,float3 n,int axis) {
    if(axis==0) return float2(n.x<0.?1.-p.y:p.y,1.-p.z);
    if(axis==1) return float2(n.y>0.?1.-p.x:p.x,1.-p.z);
    return float2(n.z>0.?1.-p.y:p.y,1.-p.x);
}
float4 blender_image(Image image,float2 uv,float2 x,float2 y,ShadingContext ctx) {
    ctx.duv_dx[0]=x-uv;ctx.duv_dy[0]=y-uv;
    return sample(image,uv,ctx);
}
'''


# Combine adjacent B-spline weights so four bilinear samples cover all 16 texels.
CUBIC_IMAGE = """
float4 blender_cubic_image(Image image,float2 size,float2 uv,ShadingContext ctx) {
    float2 pixel=uv*size-.5;
    float2 f=frac(pixel), t=1.-f;
    float2 w0=t*t*t/6., w3=f*f*f/6.;
    float2 w1=(4.-6.*f*f+3.*f*f*f)/6.;
    float2 w2=(4.-6.*t*t+3.*t*t*t)/6.;
    float2 low=w0+w1, high=w2+w3;
    float2 center=floor(pixel)+.5;
    float2 a=(center-1.+w1/low)/size, b=(center+1.+w3/high)/size;
    float4 top=lerp(sample(image,a,ctx),sample(image,float2(b.x,a.y),ctx),high.x);
    float4 bottom=lerp(sample(image,float2(a.x,b.y),ctx),sample(image,b,ctx),high.x);
    return lerp(top,bottom,high.y);
}
"""


class Compiler:
    def __init__(self, material, image_input, engine="EEVEE", *, best_effort=False, bake_input=None, curve_input=None, sky_input=None, available_attributes=None, attribute_images=None, medium=False):
        if engine not in ("EEVEE", "BLENDER_EEVEE", "BLENDER_EEVEE_NEXT", "CYCLES"):
            raise UnsupportedMaterial(f'unsupported surface engine {engine!r}')
        self.engine = "CYCLES" if engine == "CYCLES" else "EEVEE"
        self.medium = medium
        self.available_attributes = available_attributes
        self.attribute_images = attribute_images or {}
        self.bake_input = bake_input
        self.object_specific = False
        self.curve_input = curve_input
        self.sky_input = sky_input
        self.refraction = None
        self.refraction_boundary = ''
        self.uses_procedurals = False
        self.uses_sampling = False
        self.native_axes = False
        self.supports_holdout = False
        self.holdout = False
        self.active_uv_aliases = ()
        self.curve_bakes = []
        self.curve_lookup_names = set()
        self.best_effort = best_effort
        self.substitutions = []
        self.material = material
        self.image_input = image_input
        self.frames = []
        self.functions = []
        self.steps = {}
        self.cache = {}
        self.projecting = False
        self.additive = False
        self.degradations = 0
        self.visiting = set()
        self.lut_counter = 0
        self.images = {}
        self.uv_fields = {}
        self.inputs = {}
        # Numeric program inputs by field name; other fields are images or UV attributes.
        self.field_types = {}
        self.separate_volume = False
        self.numeric_fields = {}
        # The surface's representative base colour and roughness sources, exposed as the
        # program inputs `base_color` and `roughness` (see preview_inputs).
        self.preview_constants = {}
        self.preview_images = {}

    def prepare_surface(self, surface):
        """Identify properties that require a decision for the entire surface."""
        leaves = set()
        pending = [(surface, ())]
        visited = set()
        while pending:
            socket, frames = pending.pop()
            link = active_link(socket)
            if link is None:
                return
            output = link.from_socket
            node = output.node
            key = (node, output.identifier, frames)
            if key in visited:
                continue
            visited.add(key)
            if node.mute:
                return
            if node.type in ('MIX_SHADER', 'ADD_SHADER'):
                pending.extend((inp, frames) for inp in node.inputs if inp.type == 'SHADER')
            elif node.type == 'REROUTE':
                pending.append((node.inputs[0], frames))
            elif node.type in ('GROUP', 'GROUP_INPUT'):
                if node.type == 'GROUP':
                    if node.node_tree is None or node in frames:
                        return
                    owner = group_output(node)
                    target_frames = (*frames, node)
                else:
                    owner = frames[-1] if frames else None
                    target_frames = frames[:-1]
                target = group_socket(owner, output)
                if target is None:
                    return
                pending.append((target, target_frames))
            else:
                leaves.add((node, frames))
        if self.supports_holdout and leaves and all(n.type == 'HOLDOUT' for n, _ in leaves):
            self.holdout = True
            return
        refracting = [leaf for leaf in leaves if leaf[0].type == 'BSDF_REFRACTION']
        if len(refracting) != 1:
            return
        refraction, frames = refracting[0]
        if len(leaves) > 1:
            ior, color = (self.constant_input(refraction.inputs[name], frames) for name in ('IOR', 'Color'))
            if ior is None or color is None:
                return
            for node, branch_frames in leaves - {refracting[0]}:
                if node.type == 'BSDF_TRANSPARENT':
                    tint = node.inputs['Color']
                    if active_link(tint) or tuple(tint.default_value[:3]) != (1., 1., 1.):
                        return
                elif node.type == 'BSDF_PRINCIPLED':
                    # An opaque dielectric can share the refractive boundary
                    # without changing its own IOR or transmission response.
                    other = self.constant_input(node.inputs['IOR'], branch_frames)
                    if other is None or other[0].default_value != ior[0].default_value:
                        return
                    if any(nonzero_input(node.inputs[key]) for key in
                           ('Metallic', 'Thin Wall', 'Transmission Weight', 'Subsurface Weight')):
                        return
                elif node.type != 'BSDF_GLOSSY' or self.glossy_restriction(node):
                    return
            # All lobes read the same authored interface parameters.
            def parameter(location):
                socket, frames = location
                return self.preview_input(socket, width(socket), frames) or self.socket_numeric(socket, frames)
            tint = f'max({parameter(color)},float3(0.))'
            self.refraction_boundary = (f'c.specular_ior={parameter(ior)};'
                                        f'c.transmission_color={solid_tint(tint)};')
        self.refraction = refracting[0]

    @staticmethod
    def constant_input(socket, frames):
        """Find an unlinked default through reroutes and same-type group input bindings."""
        while (link := active_link(socket)) is not None:
            visited = set()
            while True:
                output = link.from_socket
                node = output.node
                if node.mute or node in visited:
                    return None
                if node.type != 'REROUTE':
                    break
                visited.add(node)
                link = reroute_link(node)
                if link is None:
                    return None
            if node.type != 'GROUP_INPUT' or not frames or output.type != socket.type:
                return None
            target = group_socket(frames[-1], output)
            if target is None or target.type != output.type:
                return None
            socket, frames = target, frames[:-1]
        return socket, frames

    @staticmethod
    def glossy_restriction(node):
        for name in ('Anisotropy', 'Rotation'):
            value = node.inputs.get(name)
            if value and (active_link(value) or value.default_value != 0):
                return name, 'anisotropic Glossy is not translated yet'
        if node.distribution not in ('GGX', 'MULTI_GGX', 'BECKMANN', 'ASHIKHMIN_SHIRLEY'):
            return 'distribution', f'{node.distribution} Glossy is not translated'
        return None

    def subsurface_transport_restriction(self):
        output = self.material.node_tree.get_output_node(self.engine)
        if output is None:
            return 'no active surface output'
        def visit_input(socket, frames, active):
            link = active_link(socket)
            # The emitted empty shader is opaque black.
            return visit(link.from_socket, frames, active) if link is not None else None
        def visit(socket, frames, active):
            node=socket.node
            identity=(node.as_pointer(),socket.identifier,tuple(n.as_pointer() for n in frames))
            if identity in active:
                return 'cyclic surface transport'
            active=active|{identity}
            if node.mute:
                bypass=muted_input(socket)
                return visit_input(bypass,frames,active) if bypass is not None else 'muted surface has no bypass'
            if node.type=='REROUTE':
                return visit_input(node.inputs[0],frames,active)
            if node.type=='GROUP':
                if node in frames:
                    return 'cyclic group surface transport'
                target=group_socket(group_output(node),socket)
                return visit_input(target,frames+[node],active) if target else 'group surface output unavailable'
            if node.type=='GROUP_INPUT':
                target=group_socket(frames[-1],socket) if frames else None
                return visit_input(target,frames[:-1],active) if target else 'group surface input unavailable'
            if node.type in ('MIX_SHADER','ADD_SHADER'):
                for source in node.inputs:
                    if source.type=='SHADER':
                        restriction=visit_input(source,frames,active)
                        if restriction:return restriction
                return None
            if node.type=='BSDF_PRINCIPLED':
                for name,expected in [('Alpha',1.),('Transmission Weight',0.),('Thin Wall',False)]:
                    source=node.inputs[name]
                    if active_link(source) or source.default_value!=expected:
                        return f'{node.name}.{name}: subsurface requires proven opaque, nontransmitting thick surfaces'
                return None
            if node.type in ('BSDF_DIFFUSE','BSDF_GLOSSY','EMISSION'):
                return None
            return f'{node.name}: {node.type} is not proven compatible with opaque subsurface transport'
        return visit_input(output.inputs['Surface'],[],set())

    def fail(self, node, socket, message):
        raise UnsupportedMaterial(f'material {self.material.name!r}: {node.name!r}.{socket}: {message}')

    def input(self, socket, desired=None):
        desired = desired or width(socket)
        link = active_link(socket)
        if link is not None:
            try:
                name, source = self.output(link.from_socket)
            except UnsupportedMaterial as error:
                if not self.best_effort or desired in ('Closure', 'Blend'):
                    raise
                expression, reason = self.try_bake(link.from_socket, desired, socket, str(error))
                if expression is not None:
                    return expression
                if socket.name in ('Normal', 'Coat Normal', 'Tangent') and socket.type == 'VECTOR':
                    field = 'TANGENT' if socket.name == 'Tangent' else 'NORMAL'
                    self.report(socket.node, socket.name, reason, f'use unperturbed shading {field.lower()}')
                    return convert(f'float3(ctx.{field}.x,-ctx.{field}.z,ctx.{field}.y)', 3, desired)
                self.report(socket.node, socket.name, reason, 'use destination socket default')
                return self.default(socket, desired)
            expression = self.reference(name)
            return convert(expression, source, desired, link.from_socket.type)
        if desired in ('Closure', 'Blend'):
            self.fail(socket.node, socket.name, 'unconnected shader socket')
        preview = self.preview_input(socket, desired)
        return preview if preview is not None else self.default(socket, desired)

    def frame_key(self, frames, socket):
        return tuple(frame.as_pointer() for frame in frames), socket.as_pointer()

    def preview_inputs(self, output):
        """Find the surface's representative BSDF and where its base colour and roughness come from.

        The representative is the heaviest Principled or Diffuse BSDF in the surface's
        shader mixture, else its heaviest Glossy BSDF. Its colour source is the constant, or
        the image read through the active UV (Mapping placement is not carried), that feeds
        Base Color, followed back through colour adjustments and the heavier side of colour
        mixes. Those values become the
        program inputs `base_color` and `roughness`, which the program reads like any input,
        so it renders unchanged. A blockout preview that cannot run material programs reads
        them as data, without the adjustments. Emission, the light a blockout keeps, becomes
        `emission_color` and `emission_luminance` from the heaviest Emission shader or emitting
        Principled BSDF, the same way.
        """
        def linked(socket):
            link = active_link(socket)
            return link if link is not None and not link.from_node.mute else None
        def closure(socket, frames, pick, depth=0):
            """The best closure `pick` ranks in this shader mixture: (rank, node, frames, ...)."""
            link = linked(socket)
            if link is None or depth > 64:
                return None
            node = link.from_node
            if node.type == 'REROUTE':
                return closure(node.inputs[0], frames, pick, depth+1)
            if node.type == 'GROUP' and node.node_tree is not None:
                group = group_output(node)
                target = group_socket(group, link.from_socket)
                return closure(target, frames+[node], pick, depth+1) if target is not None else None
            if node.type == 'GROUP_INPUT' and frames:
                target = group_socket(frames[-1], link.from_socket)
                return closure(target, frames[:-1], pick, depth+1) if target is not None else None
            if node.type in ('MIX_SHADER', 'ADD_SHADER'):
                shaders = [s for s in node.inputs if s.type == 'SHADER']
                if node.type == 'MIX_SHADER' and not active_link(node.inputs[0]):
                    factor = node.inputs[0].default_value
                    # A closure with no weight is not part of the surface; the heavier one represents it.
                    shaders = [shaders[0]] if factor <= 0 else [shaders[1]] if factor >= 1 else shaders[::-1] if factor > .5 else shaders
                found = [closure(s, frames, pick, depth+1) for s in shaders]
                return min((f for f in found if f), key=lambda f: f[0], default=None)
            found = pick(node)
            return (found[0], node, frames, *found[1:]) if found else None
        def surface(node):
            return {'BSDF_PRINCIPLED': (0, 'Base Color', 'Roughness'), 'BSDF_DIFFUSE': (0, 'Color', None),
                    'BSDF_TRANSLUCENT': (0, 'Color', None),
                    'BSDF_GLOSSY': (1, 'Color', 'Roughness')}.get(node.type)
        def emitter(node):
            if node.type == 'EMISSION':
                return 0, 'Color', 'Strength'
            strength = node.inputs.get('Emission Strength') if node.type == 'BSDF_PRINCIPLED' else None
            if strength is not None and (active_link(strength) or strength.default_value != 0):
                return 0, 'Emission Color', 'Emission Strength'
            return None
        def active_uv(socket, depth=0):
            """Whether an image vector is the active UV, ignoring Mapping placement."""
            link = linked(socket)
            if active_link(socket) is None:
                return True
            if link is None or depth > 64:
                return False
            node = link.from_node
            if node.type == 'REROUTE':
                return active_uv(node.inputs[0], depth+1)
            if node.type == 'MAPPING' and node.vector_type in ('POINT', 'TEXTURE'):
                return active_uv(node.inputs['Vector'], depth+1)
            if node.type == 'TEX_COORD':
                return link.from_socket.name == 'UV' and not node.from_instancer
            return node.type == 'UVMAP' and not node.uv_map and not node.from_instancer
        def source(socket, frames, depth=0):
            """('constant', key of the socket holding the value, that socket), ('image', node), or
            ('texture',) for an image this cannot carry (its colour is the texture's, so no constant is)."""
            if depth > 64:
                return None
            if active_link(socket) is None:
                return 'constant', self.frame_key(frames, socket), socket
            link = linked(socket)
            if link is None:
                return None
            node, out = link.from_node, link.from_socket
            if node.type == 'REROUTE':
                return source(node.inputs[0], frames, depth+1)
            if node.type in ('RGB', 'VALUE'):
                return 'constant', self.frame_key(frames, out), out
            if node.type == 'GROUP' and node.node_tree is not None:
                group = group_output(node)
                target = group_socket(group, out)
                return source(target, frames+[node], depth+1) if target is not None else None
            if node.type == 'GROUP_INPUT' and frames:
                target = group_socket(frames[-1], out)
                return source(target, frames[:-1], depth+1) if target is not None else None
            if node.type == 'TEX_IMAGE':
                if (out.name == 'Color' and node.image is not None and node.projection == 'FLAT'
                        and active_uv(node.inputs['Vector']) and image_color_operation(node) is None):
                    return 'image', node
                return 'texture',
            if width(socket) != 3:
                return None
            # Colour adjustments and mixes: the colour they start from.
            if node.type in ('CURVE_RGB', 'HUE_SAT', 'BRIGHTCONTRAST', 'GAMMA'):
                return source(node.inputs['Color'], frames, depth+1)
            if node.type in ('MIX', 'MIX_RGB') and (node.type == 'MIX_RGB' or node.data_type == 'RGBA'):
                factor, first, second = (node.inputs[0], node.inputs[6], node.inputs[7]) if node.type == 'MIX' else node.inputs[:3]
                if not active_link(factor):
                    heavier = [second, first] if factor.default_value > .5 else [first, second]
                    return next((found for found in (source(s, frames, depth+1) for s in heavier) if found), None)
                # A varying mix: a texture on either side outweighs a constant.
                found = [f for f in (source(s, frames, depth+1) for s in (first, second)) if f]
                return next((f for kind in ('image', 'texture', 'constant') for f in found if f[0] == kind), None)
            return None
        sockets = []
        found = closure(output.inputs['Surface'], [], surface)
        if found is not None:
            _, node, frames, color, roughness = found
            sockets += [('base_color', node, frames, color, (1, 3)), ('roughness', node, frames, roughness, (1,))]
        # Emission is the light a blockout keeps: its colour and strength (Blender's Strength is
        # the closure's emission_luminance).
        found = closure(output.inputs['Surface'], [], emitter)
        if found is not None:
            _, node, frames, color, strength = found
            sockets += [('emission_color', node, frames, color, (1, 3)), ('emission_luminance', node, frames, strength, (1,))]
        for field, node, frames, name, widths in sockets:
            if name is None:
                continue
            value = source(node.inputs[name], frames)
            if value is None:
                continue
            if value[0] == 'texture':
                continue
            if value[0] == 'image':
                if field in ('base_color', 'emission_color'):
                    self.preview_images.setdefault(value[1].as_pointer(), []).append(field)
                continue
            _, key, socket = value
            if width(socket) in widths:
                self.preview_constants.setdefault(key, []).append(field)

    def preview_input(self, socket, desired, frames=None):
        """The program input expression for a representative constant, registering the field."""
        fields = self.preview_constants.get(self.frame_key(self.frames if frames is None else frames, socket))
        source = width(socket)
        if not fields or desired != source:
            return None
        value = socket.default_value
        value = [float(v) for v in value[:3]] if source == 3 else float(value)
        if not all(math.isfinite(v) for v in (value if source == 3 else [value])):
            return None
        # One socket may feed both fields; each holds the value and the program reads the first.
        for field in fields:
            if self.inputs.setdefault(field, value) != value:
                return None
            self.field_types[field] = 'float3' if source == 3 else 'float'
        return f'inputs.{fields[0]}'

    def try_bake(self, source, desired, report_socket, reason):
        # A fallback for this variant must not suppress a bake on another object.
        self.object_specific = True
        if self.bake_input is None:
            return None, reason
        try:
            expression = self.baked_value(source, desired)
        except (UnsupportedMaterial, RuntimeError) as error:
            return None, f'{reason}; value bake unavailable: {error}'
        self.report(report_socket.node, report_socket.name, reason, 'object- and frame-specific CPU value texture bake')
        return expression, reason

    def baked_value(self, socket, desired):
        if self.available_attributes is not None and uv_attribute() not in self.available_attributes:
            raise UnsupportedMaterial('value baking requires an exported active render UV')
        image = self.bake_input(socket)
        encoding = image if isinstance(image, dict) else None
        if encoding is not None:
            image = encoding['image']
        field = f'baked_image_{len(self.inputs)}'
        self.inputs[field] = {'image': image}
        self.uv(None, socket.node)
        uv = self.uv_fields[uv_attribute()]
        name = f'baked_value_{len(self.functions)}'
        decode = f'*{self.numeric(encoding["scale"])}+{self.numeric(encoding["offset"])}' if encoding else ''
        self.functions.append(f'float3 {name}(ShadingContext ctx,Inputs inputs,float2 off) {{'
                              f'let uv=read_attribute(inputs.{uv},ctx);'
                              'float2 p=uv.value+uv.dx*off.x+uv.dy*off.y;'
                              f'return blender_image(inputs.{field},p,p+uv.dx,p+uv.dy,ctx).rgb{decode};}}')
        expression = f'{name}(ctx,inputs,off)'
        if socket.type == 'VECTOR' and desired == 1:
            return f'dot({expression},float3(1./3.))'
        return convert(expression, 3, desired)

    def report_transparent_shadows(self):
        if not getattr(self.material, 'use_transparent_shadow', True):
            self.report(self.material, 'Surface', 'Transparent Shadows disabled in Blender',
                        'vork transmits shadow rays through transparent surfaces, which can brighten objects behind them')

    def report(self, node, socket, reason, replacement):
        if replacement != 'object- and frame-specific CPU value texture bake':
            self.degradations += 1
        row = dict(material=self.material.name, node=node.name, socket=socket,
                   reason=reason, replacement=replacement)
        if row not in self.substitutions:
            self.substitutions.append(row)

    def numeric(self, value, *, key=None):
        """Bind a source value without making it part of the Slang module."""
        if isinstance(value, (int, float)):
            value = finite_number(value)
            ty = 'float'
        else:
            value = [finite_number(component) for component in value]
            ty = f'float{len(value)}'
        field = self.numeric_fields.get(key)
        if field is None:
            field = f'value_{len(self.field_types)}'
            self.field_types[field] = ty
            self.inputs[field] = value
            if key is not None:
                self.numeric_fields[key] = field
        return f'inputs.{field}'

    def socket_numeric(self, socket, frames=None):
        value = socket.default_value
        return self.numeric(value[:3] if width(socket) == 3 else value,
                            key=self.frame_key(self.frames if frames is None else frames, socket))

    def default(self, socket, desired):
        if socket.node.type not in ('GROUP', 'GROUP_INPUT', 'GROUP_OUTPUT', 'NORMAL') and socket.type == 'VECTOR' and socket.name in ('Normal', 'Coat Normal', 'Tangent'):
            if self.medium:
                self.fail(socket.node, socket.name, 'implicit surface frame is unavailable in medium programs')
            field = 'TANGENT' if socket.name == 'Tangent' else 'NORMAL'
            return convert(f'float3(ctx.{field}.x,-ctx.{field}.z,ctx.{field}.y)', 3, desired)
        source = width(socket)
        expression = self.socket_numeric(socket)
        return convert(expression, source, desired, socket.type)

    def output(self, socket):
        key = (tuple(frame.as_pointer() for frame in self.frames), socket.as_pointer())
        # A shared shader can feed both Surface and Shader to RGB.
        if self.projecting and socket.type == 'SHADER':
            key = ('projected', key)
        elif self.additive and socket.type == 'SHADER':
            key = ('additive', key)
        if key in self.cache:
            name, result, degraded = self.cache[key]
            self.degradations += int(degraded)
            return name, result
        node = socket.node
        if key in self.visiting:
            raise InvalidMaterial(f'material {self.material.name!r}: {node.name!r}.{socket.name}: cyclic graph')
        self.visiting.add(key)
        defaults_before = self.degradations
        name = f'node_{len(self.cache)}_{len(self.visiting)}'
        try:
            try:
                body, result = self.lower(node, socket)
            except UnsupportedMaterial as error:
                if not self.best_effort or socket.type != 'SHADER':
                    raise
                self.report(node, socket.name, str(error),
                            'diffuse surface using Color or Base Color; viewport colour otherwise')
                color = fallback_color(node)
                base = self.input(color, 3) if color is not None else self.numeric(self.material.diffuse_color[:3], key='viewport_color')
                body = f'Closure c={{}};c.base_color={base};c.specular_weight=0.;return c;'
                result = 'Closure'
        finally:
            self.visiting.remove(key)
        self.cache[key] = (name, result, self.degradations != defaults_before)
        # Keep pure emitter and transparent leaf information through group
        # outputs and reroutes. Both use ordinary Slang closures.
        ty = {3: 'float3', 1: 'float', 'Emission': 'Closure', 'Transmission': 'Closure'}.get(result, result)
        # Node bodies use typed inputs. Keep the edges until we know which
        # values are evaluated at the same shading point.
        template = Template(body)
        args = template.get_identifiers()
        self.steps[name] = ty, args
        params = ''.join(f', {self.steps[arg][0]} v_{arg}' for arg in args)
        body = template.substitute({arg: f'v_{arg}' for arg in args})
        # Keep the large selected closure local to the DAG evaluator. Metal
        # can crash compiling nested Blend returns across helper boundaries.
        # Each step still runs once per shading point, even with shared edges.
        inline = '[ForceInline]\n' if ty == 'Blend' else ''
        self.functions.append(f'{inline}{ty} step_{name}(ShadingContext ctx,Inputs inputs,float2 off{params}) {{\n{body}\n}}')
        return name, result

    def reference(self, name):
        if name in self.steps:
            return '${' + name + '}'
        return f'{name}(ctx,inputs,off)'

    def evaluator(self, root):
        """Evaluate the dependency graph once per (context, inputs, offset).

        A bump height may be sampled at several offsets. Each evaluation
        gets its own locals. Sharing across those calls would flatten bumps.
        """
        needed = {root}
        # Children were lowered before parents, so one reverse walk closes
        # the dependency set and one forward walk emits it in order.
        for name in reversed(self.steps):
            if name in needed:
                needed.update(self.steps[name][1])
        lines = [f'{self.steps[root][0]} {root}(ShadingContext ctx,Inputs inputs,float2 off) {{']
        for name, (ty, inputs) in self.steps.items():
            if name in needed:
                args = ''.join(f',v_{arg}' for arg in inputs)
                lines.append(f'{ty} v_{name}=step_{name}(ctx,inputs,off{args});')
        lines.append(f'return v_{root};}}')
        return '\n'.join(lines)

    def uv(self, name, node):
        if getattr(node, 'from_instancer', False):
            self.fail(node, 'UV', 'instancer UV coordinates are not translated')
        attribute = uv_attribute(name)
        if self.available_attributes is not None and attribute not in self.available_attributes:
            if not self.best_effort:
                self.fail(node, name or 'UV', f'missing exported source UV {attribute}')
            self.report(node, name or 'UV', f'missing exported source UV {attribute}', 'zero UV for this primitive variant')
            return 'return float3(0.);', 3
        if attribute not in self.uv_fields:
            field = 'uv_' + str(len(self.uv_fields))
            self.uv_fields[attribute] = field
            self.inputs[field] = dict(attribute=attribute)
        field = self.uv_fields[attribute]
        return (f'let uv=read_attribute(inputs.{field},ctx);'
                'float2 p=uv.value+uv.dx*off.x+uv.dy*off.y;'
                'return float3(p.x,1.-p.y,0.);', 3)

    def generated(self, node, socket):
        if getattr(node, 'from_instancer', False):
            self.fail(node, socket.name, 'instancer Generated coordinates are not translated')
        from .source_coordinates import GENERATED
        if self.available_attributes is not None and GENERATED in self.available_attributes:
            self.field_types['source_generated'] = 'Attribute<float3>'
            self.inputs['source_generated'] = dict(attribute=GENERATED)
            return ('let p=read_attribute(inputs.source_generated,ctx);'
                    'return p.value+p.dx*off.x+p.dy*off.y;', 3)
        if not self.best_effort:
            self.fail(node, socket.name, 'source Generated/ORCO coordinates are not retained for this primitive')
        self.report(node, socket.name, 'source Generated/ORCO coordinates are not retained for this primitive',
                    'normalized imported rest bounds; Generated coordinates approximated')
        return 'float3 p=texture_coordinate(ctx,off).Generated;return float3(p.x,1.-p.z,p.y);', 3

    def object_axes(self, variable):
        if self.native_axes:
            return variable
        return f'float3({variable}.x,-{variable}.z,{variable}.y)'

    def procedural_coordinates(self, node, socket):
        if active_link(node.inputs['Vector']):
            return self.input(node.inputs['Vector'], 3)
        body, _ = self.generated(node, socket)
        helper = f'generated_{len(self.functions)}'
        self.functions.append(f'float3 {helper}(ShadingContext ctx, Inputs inputs, float2 off) {{{body}}}')
        return f'{helper}(ctx,inputs,off)'

    def texture_helper(self, filename):
        source = Path(__file__).with_name(filename).read_text(encoding='utf-8')
        if source not in self.functions:
            self.functions.append(source)

    # The optional data backend records operations during the same traversal.
    record = None

    def bsdf_normal(self, node, name='Normal'):
        # A linked vector can come from a mix or arbitrary vector math.
        # Convert it to a direction only at the BSDF socket. Other consumers
        # of the same node still need its original magnitude.
        if not active_link(node.inputs[name]):
            return 'ctx.NORMAL'
        helper = '''float3 blender_bsdf_normal(float3 n,float3 fallback) {
    float3 v=float3(n.x,n.z,-n.y);
    return dot(v,v)>0. ? normalize(v) : fallback;
}'''
        if helper not in self.functions:
            self.functions.append(helper)
        v = self.input(node.inputs[name], 3)
        return f'blender_bsdf_normal({v},ctx.NORMAL)'

    def lower(self, node, socket):
        get = lambda name, desired=None: self.input(node.inputs[name], desired)
        if node.mute:
            bypass = muted_input(socket)
            if bypass is None:
                self.fail(node, socket.name, 'muted output has no bypass')
            if socket.type == 'SHADER':
                link = active_link(bypass)
                if link is None:
                    self.fail(node, socket.name, 'unconnected muted shader bypass')
                name, result = self.output(link.from_socket)
                return f'return {self.reference(name)};', result
            return f'return {self.input(bypass, width(socket))};', width(socket)
        if self.medium and node.type in ('TEX_COORD','UVMAP','NEW_GEOMETRY','LAYER_WEIGHT','FRESNEL','NORMAL_MAP','BUMP','TEX_IMAGE','TEX_SKY'):
            self.fail(node, socket.name, 'surface context/image inputs are unavailable in numeric medium programs')
        if node.type == 'SHADERTORGB' and not self.medium:
            link = active_link(node.inputs['Shader'])
            if not link:
                return ('return 0.;', 1) if socket.name == 'Alpha' else ('return float3(0.);', 3)
            if link.from_node.type != 'EMISSION' or link.from_node.mute:
                reason = 'Shader to RGB requires EEVEE lighting inside the material'
                if not self.best_effort:
                    self.fail(node, socket.name, reason)
                self.report(node, socket.name, reason,
                            'emission and diffuse tint under a camera-facing light, without shadows')
            previous = self.projecting
            self.projecting = True
            try:
                name, _ = self.shader_output(link.from_socket)
            finally:
                self.projecting = previous
            value = self.reference(name)
            if socket.name == 'Alpha':
                return f'return {value}.a;', 1
            return f'return {value}.rgb;', 3
        if node.type == 'AMBIENT_OCCLUSION' and self.best_effort and not self.medium:
            from . import occlusion
            spec = occlusion.request(node)
            field = occlusion.attribute(spec) if spec else None
            reason = 'Ambient Occlusion is not evaluated at each shading point'
            if field and self.available_attributes and field in self.available_attributes:
                self.field_types[field] = 'Attribute<float>'
                self.inputs[field] = dict(attribute=field)
                sample = f'read_attribute(inputs.{field},ctx)'
                value = f'({sample}.value+{sample}.dx*off.x+{sample}.dy*off.y)'
                self.report(node, socket.name, reason, 'interpolated mesh corner occlusion, local opaque triangles only')
            else:
                self.report(node, socket.name, reason, 'no compatible corner field, assuming unoccluded')
                value = '1.'
            if socket.name == 'Color':
                return f'return {get("Color", 3)}*{value};', 3
            return f'return {value};', 1
        if node.type == 'LIGHT_PATH' and socket.name == 'Is Camera Ray' and not self.medium:
            return 'return float(ctx.is_camera_ray);', 1
        if node.type == 'LIGHT_PATH' and self.best_effort:
            if socket.name in ('Is Camera Ray','Is Shadow Ray','Is Diffuse Ray','Is Glossy Ray','Is Singular Ray','Is Reflection Ray','Is Transmission Ray','Ray Depth','Diffuse Depth','Glossy Depth','Transparent Depth','Transmission Depth'):
                value = '1.' if socket.name == 'Is Camera Ray' else '0.'
                self.report(node, socket.name, 'ray-kind and depth context is not exposed to surface programs',
                            f'constant {value} (primary camera value) for every ray')
                return f'return {value};', 1
        if node.type in ('GROUP', 'GROUP_INPUT'):
            with group_input(self.frames, socket) as target:
                if target is None:
                    self.fail(node, socket.name, 'missing group interface socket')
                if target.type == 'SHADER':
                    link = active_link(target)
                    if link is None:
                        self.fail(node, socket.name, 'unconnected group shader socket')
                    name, result = self.output(link.from_socket)
                    return f'return {self.reference(name)};', result
                return f'return {self.input(target, width(socket))};', width(socket)
        if node.type in ('RGB', 'VALUE'):
            preview = self.preview_input(socket, width(socket))
            value = preview or self.socket_numeric(socket)
            return f'return {value};', width(socket)
        if node.type == 'VERTEX_COLOR' or (node.type == 'ATTRIBUTE' and node.attribute_type == 'GEOMETRY'):
            from .geometry import color_attribute, numeric_attribute
            name = node.layer_name if node.type == 'VERTEX_COLOR' else node.attribute_name
            attribute = color_attribute(None if node.type == 'VERTEX_COLOR' and not name else name)
            available = self.available_attributes or ()
            if node.type == 'ATTRIBUTE' and attribute not in available and attribute not in self.attribute_images:
                numeric = numeric_attribute(name)
                for kind, count in (('SCALAR', 1), ('VEC2', 2), ('VEC3', 3), ('VEC4', 4)):
                    if numeric + '_' + kind not in available:
                        continue
                    field = 'numeric_' + name.encode('utf8').hex()
                    scalar_type = 'float' if count == 1 else f'float{count}'
                    self.field_types[field] = f'Attribute<{scalar_type}>'
                    self.inputs[field] = dict(attribute=numeric)
                    sample = (f'let attr=read_attribute(inputs.{field},ctx);'
                              'let v=attr.value+attr.dx*off.x+attr.dy*off.y;')
                    value = 'v'
                    vector = {1: f'float3({value})', 2: f'float3({value},0.0)',
                              3: value, 4: f'{value}.xyz'}[count]
                    if socket.identifier == 'Fac':
                        scalar = value if count == 1 else (f'{value}.x' if count == 2 and self.engine == 'CYCLES'
                                                            else f'dot({vector},float3(1.0/3.0))')
                        return sample + f'return {scalar};', 1
                    if socket.name == 'Alpha':
                        alpha = f'{value}.w' if count == 4 else '1.0'
                        return sample + f'return {alpha};', 1
                    return sample + f'return {vector};', 3
            if attribute in self.attribute_images:
                if self.available_attributes is None or "_VORK_0_HAIR_COORDINATES" not in self.available_attributes:
                    self.fail(node, socket.name, "missing exported strand coordinates")
                if socket.name not in ('Color', 'Alpha', 'Vector'):
                    self.fail(node, socket.name, 'named color scalar conversion is not translated')
                self.field_types['strand_coordinates'] = 'Attribute<float3>'
                self.inputs['strand_coordinates'] = dict(attribute='_VORK_0_HAIR_COORDINATES')
                field = 'root_color_' + name.encode('utf8').hex()
                self.field_types[field] = 'Image'
                self.inputs[field] = dict(image=self.attribute_images[attribute])
                channel = 'w' if socket.name == 'Alpha' else 'xyz'
                return (f'float2 uv=read_attribute(inputs.strand_coordinates,ctx).value.xy;'
                        f'return blender_image(inputs.{field},uv,uv,uv,ctx).{channel};',
                        1 if socket.name == 'Alpha' else 3)
            if self.available_attributes is None or attribute not in self.available_attributes:
                self.fail(node, socket.name, f'missing exported color {name or attribute!r}')
            if socket.name not in ('Color', 'Alpha', 'Vector', 'Fac', 'Factor'):
                self.fail(node, socket.name, 'named color scalar conversion is not translated')
            field = 'color_' + name.encode('utf8').hex()
            self.field_types[field] = 'Attribute<float4>'
            self.inputs[field] = dict(attribute=attribute)
            if socket.identifier == 'Fac':
                return (f'let attr=read_attribute(inputs.{field},ctx);'
                        'return dot((attr.value+attr.dx*off.x+attr.dy*off.y).xyz,float3(1./3.));', 1)
            channel = 'w' if socket.name == 'Alpha' else 'xyz'
            return (f'let attr=read_attribute(inputs.{field},ctx);'
                    f'return (attr.value+attr.dx*off.x+attr.dy*off.y).{channel};',
                    1 if socket.name == 'Alpha' else 3)
        if node.type == 'OBJECT_INFO' and not self.medium:
            if socket.name in ('Color', 'Alpha') and self.native_axes:
                self.field_types['object_color'] = 'float4'
                self.inputs['object_color'] = [1.] * 4
                if socket.name == 'Alpha':
                    return 'return inputs.object_color.w;', 1
                return 'return inputs.object_color.xyz;', 3
            if socket.name == 'Random' and self.best_effort:
                self.uses_sampling = True
                self.report(node, socket.name, 'Cycles instance seeds are unavailable',
                            'hash the renderer instance index, which can vary across material parts and exports')
                return 'return float(pixel_hash(ctx.instance_index+1u)>>8u)*(1./16777216.);', 1
        if node.type == 'HAIR_INFO' and socket.name == 'Is Strand':
            return ('return 1.;' if '_VORK_0_HAIR_COORDINATES' in (self.available_attributes or ())
                    else 'return 0.;'), 1
        if node.type == 'HAIR_INFO' and socket.name in ('Intercept', 'Random'):
            if self.available_attributes is None or '_VORK_0_HAIR_COORDINATES' not in self.available_attributes:
                self.fail(node, socket.name, 'missing exported strand coordinates')
            if socket.name == 'Random':
                return f'return {self.strand_random()};', 1
            self.field_types['strand_coordinates'] = 'Attribute<float3>'
            self.inputs['strand_coordinates'] = dict(attribute='_VORK_0_HAIR_COORDINATES')
            return 'return read_attribute(inputs.strand_coordinates,ctx).value.z;', 1
        graph = numeric_nodes.program(node, socket)
        if graph is not None:
            result = numeric_nodes.evaluate(node, graph, self.input, authored=self.socket_numeric)
            if self.record and graph.record:
                op, kind, order, payload = graph.record
                self.record(op, kind, payload, order)
            return result
        if node.type == 'REROUTE':
            link = reroute_link(node)
            if link is None:
                self.fail(node, socket.name, 'unconnected reroute')
            name, result = self.output(link.from_socket)
            return f'return {self.reference(name)};', result
        if node.type == 'CURVE_FLOAT' and not self.medium:
            curve = self.curve(node)
            value = get('Value', 1)
            return f'float x={value};return lerp(x,{curve}_x(x,inputs,ctx),{get("Factor",1)});', 1
        if node.type == 'VECTOR_ROTATE':
            vector, center = get('Vector', 3), get('Center', 3)
            body = f'float3 center={center};float3 p=({vector})-center;'
            axes = dict(X_AXIS='float3(1,0,0)', Y_AXIS='float3(0,1,0)', Z_AXIS='float3(0,0,1)')
            if node.rotation_type == 'EULER_XYZ':
                body += f'float3 angles={get("Rotation",3)};'
                rotations = list(zip(axes.values(), ('angles.x', 'angles.y', 'angles.z')))
                if node.invert:
                    rotations.reverse()
            else:
                axis = axes.get(node.rotation_type) or get('Axis', 3)
                rotations = [(axis, get('Angle', 1))]
            for axis, angle in rotations:
                sign = '-' if node.invert else ''
                body += (f'{{float3 a={axis};float t={sign}({angle});'
                         'if(dot(a,a)>0.){a=normalize(a);p=p*cos(t)+cross(a,p)*sin(t)+a*dot(a,p)*(1.-cos(t));}}')
            return body + 'return p+center;', 3
        if node.type == 'TEX_WHITE_NOISE' and not self.medium:
            self.uses_procedurals = True
            self.texture_helper('texture_noise.slang')
            dims = int(node.noise_dimensions[0])
            vector = 'float3(0.)' if dims == 1 else get('Vector', 3)
            w = get('W', 1) if dims in (1, 4) else '0.'
            field = '.x' if socket.name == 'Value' else ''
            return f'return whiteField({vector},{w},{dims}){field};', width(socket)
        if node.type == 'TEX_GABOR' and self.best_effort and not self.medium:
            self.uses_procedurals = True
            vector = self.procedural_coordinates(node, socket)
            dims = int(node.gabor_type[0])
            orientation = next(i for i in node.inputs if i.enabled and i.name == 'Orientation')
            field, size = ('orientation', 1) if dims == 2 else ('direction', 3)
            self.report(node, socket.name, 'Gabor kernel placement can differ',
                        'vork Gabor with source frequency, anisotropy and orientation')
            return (f'GaborOptions opt=GaborOptions();opt.dimensions={dims};'
                    f'opt.scale={get("Scale",1)};opt.frequency={get("Frequency",1)};'
                    f'opt.anisotropy={get("Anisotropy",1)};opt.{field}={self.input(orientation,size)};'
                    f'return gabor({vector},opt).{socket.identifier.lower()};', 1)
        if node.type in ('TEX_CHECKER', 'TEX_BRICK', 'TEX_MAGIC') and not self.medium:
            vector = self.procedural_coordinates(node, socket)
            if node.type == 'TEX_CHECKER':
                body = (f'float3 p=floor((({vector})*({get("Scale",1)})+float3(1e-6))*0.999999);'
                        'float f=float((int(p.x)+int(p.y)+int(p.z))&1);')
                if socket.name == 'Color':
                    return body + f'return lerp({get("Color2",3)},{get("Color1",3)},f);', 3
                return body + 'return f;', 1
            if node.type == 'TEX_MAGIC':
                # Channel updates inferred from constant-coordinate Cycles
                # samples at successive depths. Each uses the previous state.
                updates = (
                    'y=-cos(x-y+z)', 'x=cos(-x+y+z)', 'z=-sin(x+y+z)',
                    'x=-cos(x-y+z)', 'y=sin(x-y-z)', 'y=-cos(-x+y+z)',
                    'x=cos(x+y+z)', 'z=sin(x+y-z)', 'x=-cos(x+y-z)', 'y=-sin(x-y+z)',
                )
                body = (f'float3 p=({vector})*({get("Scale",1)})*5.;'
                        f'float d={get("Distortion",1)};'
                        'float x=sin(p.x+p.y+p.z),y=cos(-p.x+p.y-p.z),z=-cos(-p.x-p.y+p.z);')
                if node.turbulence_depth:
                    body += 'x*=d;y*=d;z*=d;'
                    for update in updates[:node.turbulence_depth]:
                        body += update + '*d;'
                body += 'float3 c=0.5-float3(x,y,z)/(d==0.?1.:2.*d);'
                if socket.name == 'Color':
                    return body + 'return c;', 3
                return body + 'return (c.x+c.y+c.z)/3.;', 1
            self.uses_procedurals = True
            self.report(node, socket.name, 'Brick colour randomization differs', 'vork Brick with source settings')
            body = 'BrickOptions o=BrickOptions();'
            for i in node.inputs:
                if i.enabled and i.name != 'Vector':
                    key = i.name.lower().replace(' ', '_')
                    body += f'o.{key}={get(i.name, width(i))};'
            for key in ('offset', 'squash'):
                body += f'o.{key}={self.numeric(getattr(node,key))};'
                body += f'o.{key}_frequency={int(getattr(node,key+"_frequency"))};'
            result = 'color' if socket.name == 'Color' else 'factor'
            return body + f'return brick({vector},o).{result};', width(socket)
        if node.type in ('TEX_WAVE', 'TEX_VORONOI') and not self.medium:
            self.uses_procedurals = True
            wave = node.type == 'TEX_WAVE'
            dimensions = 3 if wave else int(node.voronoi_dimensions[0])
            vector = 'float3(0.)' if dimensions == 1 else self.procedural_coordinates(node, socket)
            fields = {i.name.lower().replace(' ', '_'): get(i.name, 1)
                      for i in node.inputs if i.enabled and i.name != 'Vector'}
            if wave:
                direction = node.bands_direction if node.wave_type == 'BANDS' else node.rings_direction
                fields.update(type='WaveType.' + node.wave_type.title(),
                              profile='WaveProfile.' + node.wave_profile.title(),
                              direction='WaveDirection.' + ('Diagonal' if direction == 'SPHERICAL' else direction.title()))
                options = 'WaveOptions'
                self.texture_helper('texture_noise.slang')
                expression = f'textureWave({vector},options)'
                result_width = 1
            else:
                fields.update(feature='VoronoiFeature.' + node.feature.title(),
                              dimensions=str(dimensions), normalize=str(node.normalize).lower(),
                              metric='DistanceMetric.' + node.distance.title())
                options = 'VoronoiOptions'
                expression = f'voronoi({vector},options).{socket.name.lower()}'
                result_width = 3 if socket.name in ('Position', 'Color') else 1
                if (dimensions == 3 and node.feature in ('F1', 'F2') and node.distance == 'EUCLIDEAN'
                        and not active_link(node.inputs['Detail']) and not node.inputs['Detail'].default_value):
                    self.texture_helper('texture_cells.slang')
                    expression = f'nearestCell({vector},options).{socket.name.lower()}'
                else:
                    # std divides by the full unit-cell diagonal in the chosen metric.
                    # Blender uses the jittered half-cell for F1, twice that for F2.
                    # Edge distance uses the scalar half-cell under every metric.
                    edge = node.feature == 'DISTANCE_TO_EDGE'
                    if edge or node.feature == 'N_SPHERE_RADIUS' or dimensions == 1:
                        fields['metric'] = 'DistanceMetric.Euclidean'
                    if node.normalize and socket.name == 'Distance':
                        scale = f'2.*sqrt({dimensions}.)' if edge else '1.' if node.feature == 'F2' else '2.'
                        expression += f'*({scale})/(1.+saturate(options.randomness))'
                    self.report(node, socket.name, 'Voronoi cell seeds can differ', 'vork Voronoi with source settings')
            body = f'{options} options = {options}();'
            body += ''.join(f'options.{k}={v};' for k, v in fields.items())
            return body + f'return {expression};', result_width
        if node.type == 'TEX_NOISE' and socket.identifier in ('Color', 'Fac'):
            if self.medium:
                self.fail(node, socket.name, 'Noise Texture is translated only for surface programs')
            mode = {'FBM': 'FBM', 'MULTIFRACTAL': 'Multifractal',
                    'HYBRID_MULTIFRACTAL': 'Hybrid_Multifractal', 'RIDGED_MULTIFRACTAL': 'Ridged_Multifractal',
                    'HETERO_TERRAIN': 'Hetero_Terrain'}.get(node.noise_type)
            dimensions = {'1D': 1, '2D': 2, '3D': 3, '4D': 4}.get(node.noise_dimensions)
            if mode is None or dimensions is None:
                self.fail(node, socket.name, 'unknown Noise Texture type or dimension')
            result = 3 if socket.identifier == 'Color' else 1
            coordinates = 'float3(0.)' if dimensions == 1 else self.procedural_coordinates(node, socket)
            fields = {name.lower(): get(name, 1)
                      for name in ('Scale', 'Detail', 'Roughness', 'Lacunarity', 'Distortion')}
            fields.update(
                normalize=str(node.normalize and mode == 'FBM').lower(),
                type=f'NoiseType.{mode}',
                dimensions=str(dimensions),
            )
            if dimensions in (1, 4):
                fields['w'] = get('W', 1)
            if mode in ('Hybrid_Multifractal', 'Ridged_Multifractal', 'Hetero_Terrain'):
                fields['offset'] = get('Offset', 1)
            if mode in ('Hybrid_Multifractal', 'Ridged_Multifractal'):
                fields['gain'] = get('Gain', 1)
            options = 'NoiseOptions options = NoiseOptions();'
            options += ''.join(f'options.{field}={value};' for field, value in fields.items())
            self.uses_procedurals = True
            self.texture_helper('texture_noise.slang')
            function = 'textureNoiseColor' if result == 3 else 'textureNoise'
            return f'{options}return {function}({coordinates},options);', result
        if node.type == 'TEX_GRADIENT':
            coordinates = self.procedural_coordinates(node, socket)
            expressions = {
                'LINEAR': 'p.x',
                'QUADRATIC': 'max(p.x,0.)*max(p.x,0.)',
                'EASING': 'saturate(p.x)*saturate(p.x)*(3.-2.*saturate(p.x))',
                'DIAGONAL': '(p.x+p.y)*.5',
                'RADIAL': 'atan2(p.y,p.x)/6.283185307179586+.5',
                'SPHERICAL': 'max(1.-length(p),0.)',
                'QUADRATIC_SPHERE': 'max(1.-length(p),0.)*max(1.-length(p),0.)',
            }
            if node.gradient_type not in expressions:
                self.fail(node, socket.name, 'unknown gradient type')
            value = 'float3(value)' if socket.name == 'Color' else 'value'
            return (f'float3 p={coordinates};float value=saturate({expressions[node.gradient_type]});return {value};',
                    3 if socket.name == 'Color' else 1)
        if node.type == 'TEX_COORD':
            if socket.name == 'UV':
                if self.record:
                    self.record('uv', 'vector')
                return self.uv(None, node)
            if node.object is not None:
                self.fail(node, socket.name, 'external coordinate objects are not translated')
            if socket.name == 'Generated':
                return self.generated(node, socket)
            if socket.name in ('Object', 'Normal'):
                return f'float3 p=texture_coordinate(ctx,off).{socket.name};return {self.object_axes("p")};', 3
            if socket.name == 'Reflection' and self.engine == 'CYCLES':
                return ('float3 v=normalize(ctx.incoming+ctx.incoming_dx*off.x+ctx.incoming_dy*off.y);'
                        'float3 n=normalize(ctx.NORMAL+ctx.unperturbed_normal_dx*off.x+ctx.unperturbed_normal_dy*off.y);'
                        'float3 p=reflect(-v,n);return float3(p.x,-p.z,p.y);', 3)
            self.fail(node, socket.name, 'coordinate output is not translated')
        if node.type == 'UVMAP':
            if self.record and not node.uv_map:
                self.record('uv', 'vector')
            return self.uv(node.uv_map or None, node)
        if node.type == 'MAPPING':
            # Point transforms scale before rotation and translate afterwards.
            # Keep linked values in the socket graph so bump offsets propagate.
            linked = {i.name for i in node.inputs if i.name != 'Vector' and active_link(i)}
            supported = {'POINT': {'Location', 'Scale'}, 'VECTOR': {'Scale'}}.get(node.vector_type, set())
            for name in sorted(linked - supported):
                self.fail(node, name, 'linked mapping parameter is not translated')
            rotation = Euler(tuple(node.inputs['Rotation'].default_value), 'XYZ').to_matrix()
            scale = Vector(node.inputs['Scale'].default_value)
            location = Vector(node.inputs['Location'].default_value) if node.inputs.get('Location') else Vector((0, 0, 0))
            matrix = rotation if 'Scale' in linked else rotation @ Matrix.Diagonal(scale)
            if node.vector_type in ('TEXTURE', 'NORMAL'):
                if any(v == 0 for v in scale):
                    self.fail(node, 'Scale', 'singular inverse mapping')
                matrix.invert()
                if node.vector_type == 'NORMAL':
                    matrix.transpose()
                else:
                    location = -(matrix @ location)
            if 'Location' in linked or node.vector_type not in ('POINT', 'TEXTURE'):
                location = Vector((0, 0, 0))
            rows = [(self.numeric(row), self.numeric(offset)) for row, offset in zip(matrix, location)]
            components = [f'dot(p,{row})+{offset}' for row, offset in rows]
            expression = 'float3(' + ','.join(components) + ')'
            if node.vector_type == 'NORMAL':
                expression = f'normalize({expression})'
            point = get('Vector', 3)
            if 'Scale' in linked:
                point = f'({point})*({get("Scale", 3)})'
            if 'Location' in linked:
                expression += f'+({get("Location", 3)})'
            if self.record and not linked and node.vector_type != 'NORMAL':
                self.record('affine', 'vector', tuple(v.removeprefix('inputs.') for pair in rows for v in pair))
            return f'float3 p={point};return {expression};', 3
        if node.type == 'TEX_SKY':
            if (self.engine != 'CYCLES' or self.sky_input is None or node.sky_type not in ('HOSEK_WILKIE', 'PREETHAM')
                    or not active_link(node.inputs['Vector'])):
                self.fail(node, socket.name, 'Sky Texture lookup supports Cycles Hosek/Wilkie and Preetham with an explicit direction')
            direction = get('Vector', 3)
            field = self.sky_input(node)
            self.inputs[field] = {'image': field}
            self.report(node, socket.name, 'analytic sky is sampled at export', 'scene-linear lat-long lookup at the source direction')
            return (f'float3 p={direction};float3 d=normalize(float3(p.x,p.z,-p.y));'
                    'float u=dot(d.xz,d.xz)>0. ? atan2(d.z,d.x)/6.283185307179586+0.5 : 0.5;'
                    f'return sample(inputs.{field},float2(u,acos(clamp(d.y,-1.,1.))/3.141592653589793),ctx).rgb;', 3)
        if node.type == 'TEX_IMAGE':
            if node.image is None:
                self.fail(node, socket.name, 'missing image')
            alpha = socket.name == 'Alpha'
            for active, reason, approximation in (
                    (node.extension == 'CLIP', 'transparent border filtering is unavailable',
                     'discard samples outside the unit square and clamp the filter footprint inside'),
                    (node.interpolation == 'Smart', 'automatic image interpolation is unavailable',
                     'use cubic filtering')):
                if active:
                    if not self.best_effort:
                        self.fail(node, socket.name, reason)
                    self.report(node, socket.name, reason, approximation)
            if node.projection not in ('FLAT', 'BOX', 'SPHERE', 'TUBE'):
                self.fail(node, socket.name, f'{node.projection} projection is not translated')
            if alpha and node.image.alpha_mode == 'NONE' and node.extension != 'CLIP':
                return 'return 1.;', 1
            key = node.as_pointer()
            if key not in self.images:
                # A representative image is named for its fields; the program reads the first.
                field, *aliases = self.preview_images.get(key, [f'image_{len(self.images)}'])
                image_name = self.image_input(node)
                encoding = image_name if isinstance(image_name, dict) else None
                self.images[key] = (field, encoding)
                for name in [field, *aliases]:
                    self.inputs[name] = {'image': encoding['image'] if encoding else image_name}
            field, encoding = self.images[key]
            if encoding:
                if not self.best_effort:
                    self.fail(node, socket.name, 'image export requires a reported encoding substitution')
                self.report(node, socket.name, encoding.get('reason','source image exported with range encoding'), encoding['replacement'])
            # Coordinates cross an evaluation boundary. A linked graph needs
            # fresh locals for each neighbour, just like an implicit UV lookup.
            if active_link(node.inputs['Vector']):
                body = f'return {get("Vector", 3)};'
            else:
                body, _ = self.uv(None, node)
            name = f'image_uv_{len(self.functions)}'
            self.functions.append(f'float3 {name}(ShadingContext ctx,Inputs inputs,float2 off) {{{body}}}')
            coordinate = f'{name}(ctx,inputs,off)'
            # Reevaluate the complete coordinate expression at the footprint neighbours.
            body = f'float3 p={coordinate};off.x+=1.;float3 px={coordinate};off.x-=1.;off.y+=1.;float3 py={coordinate};off.y-=1.;\n'
            def sample_at(uv, dx, dy):
                if alpha and node.image.alpha_mode == 'NONE':
                    sample = 'float4(1.)'
                elif node.interpolation in ('Cubic', 'Smart'):
                    if CUBIC_IMAGE not in self.functions:
                        self.functions.append(CUBIC_IMAGE)
                    width, height = node.image.size
                    sample = f'blender_cubic_image(inputs.{field},{self.numeric([width, height], key=(key, "image_size"))},{uv},ctx)'
                else:
                    sample = f'blender_image(inputs.{field},{uv},{dx},{dy},ctx)'
                if node.extension == 'CLIP':
                    return f'(all({uv}>=0.) && all({uv}<=1.) ? {sample} : float4(0.))'
                return sample

            if node.projection == 'FLAT':
                lookup = sample_at('float2(p.x,1.-p.y)', 'float2(px.x,1.-px.y)', 'float2(py.x,1.-py.y)')
                body += f'float4 value={lookup};'
            elif node.projection in ('TUBE', 'SPHERE'):
                sphere = str(node.projection == 'SPHERE').lower()
                body += (f'float2 uv=blender_radial_uv(p,{sphere});'
                         f'float2 ux=blender_radial_uv(px,{sphere});'
                         f'float2 uy=blender_radial_uv(py,{sphere});'
                         'ux.x-=round(ux.x-uv.x);uy.x-=round(uy.x-uv.x);')
                body += f'float4 value={sample_at("uv","ux","uy")};'
            else:
                lookup = sample_at('blender_box_uv(p,n,axis)', 'blender_box_uv(px,n,axis)', 'blender_box_uv(py,n,axis)')
                body += f'''float3 normal=texture_coordinate(ctx,off).Normal;
float3 n={self.object_axes('normal')};
float3 weights=blender_box_weights(n,{self.numeric(node.projection_blend)});
float4 value=float4(0.);
for(int axis=0;axis<3;axis++) {{
    if(weights[axis]>0.) value+=weights[axis]*{lookup};
}}'''
            if encoding:
                body += f'value.rgb=value.rgb*{self.numeric(encoding["scale"])}+{self.numeric(encoding["offset"])};'
            if alpha:
                return body + 'return value.a;', 1
            operation = image_color_operation(node)
            if operation == 'unpremultiply':
                return body + 'return value.a>0.?value.rgb/value.a:float3(0.);', 3
            if self.record and not encoding and node.projection == 'FLAT' and node.interpolation == 'Linear' and node.extension == 'REPEAT':
                self.record('image', 'color', field)
            return body + 'return value.rgb;', 3
        if node.type == 'VALTORGB':
            ramp=node.color_ramp
            interpolation={'CONSTANT':'Constant','LINEAR':'Linear','EASE':'Ease','CARDINAL':'Cardinal','B_SPLINE':'B_Spline'}[ramp.interpolation]
            hue={'NEAR':'Near','FAR':'Far','CW':'CW','CCW':'CCW'}[ramp.hue_interpolation]
            knots = [(self.numeric(e.position), self.numeric(e.color[:])) for e in ramp.elements]
            stops = ','.join('{'+position+','+color+'}' for position, color in knots)
            channel='a' if socket.name=='Alpha' else 'rgb'
            factor = get('Fac', 1)
            if self.record and channel == 'rgb' and ramp.color_mode == 'RGB' and ramp.interpolation == 'LINEAR':
                self.record('ramp', 'color', tuple(v.removeprefix('inputs.') for pair in knots for v in pair))
            return f'RampStop stops[{len(ramp.elements)}]={{{stops}}};return color_ramp({factor},stops,RampInterpolation::{interpolation},RampColorMode::{ramp.color_mode},HueInterpolation::{hue}).{channel};',1 if channel=='a' else 3
        if node.type == 'LAYER_WEIGHT':
            if socket.name == 'Fresnel':
                normal=get('Normal',3) if active_link(node.inputs['Normal']) else 'float3(ctx.NORMAL.x,-ctx.NORMAL.z,ctx.NORMAL.y)'
                return f'float3 n={normal};return Layer_Weight_Fresnel({get("Blend",1)},float3(n.x,n.z,-n.y),ctx);',1
            if socket.name!='Facing':
                self.fail(node,socket.name,'unknown Layer Weight output')
            normal=get('Normal',3) if active_link(node.inputs['Normal']) else 'float3(surface_normal.x,-surface_normal.z,surface_normal.y)'
            return f'''float3 surface_normal=ctx.NORMAL+ctx.unperturbed_normal_dx*off.x+ctx.unperturbed_normal_dy*off.y;
float3 incoming=ctx.incoming+ctx.incoming_dx*off.x+ctx.incoming_dy*off.y;
float3 n={normal};float3 v=float3(incoming.x,-incoming.z,incoming.y);
float facing=abs(dot(normalize(n),normalize(v)));float blend={get('Blend',1)};
if(blend>=1.) return facing<1.?1.:0.;
float exponent=blend<.5?2.*blend:.5/(1.-blend);
return 1.-pow(facing,exponent);''',1
        if node.type == 'EEVEE_SPECULAR':
            reason = 'EEVEE Specular uses a different reflection model'
            if not self.best_effort:
                self.fail(node, socket.name, reason)
            self.report(node, socket.name, reason,
                        'OpenPBR dielectric matching normal-incidence specular colour with a GGX coat')
            body = f'Closure c={{}};c.base_color={get("Base Color",3)};'
            body += dielectric_reflection(get('Specular',3), get('Roughness',1))
            body += (f'c.emission_color={get("Emissive Color",3)};c.emission_luminance=1.;'
                     f'c.geometry_opacity=1.-saturate({get("Transparency",1)});'
                     f'c.coat_weight={get("Clear Coat",1)};c.coat_roughness={get("Clear Coat Roughness",1)};')
            for source, target in [('Normal', 'geometry_normal'), ('Clear Coat Normal', 'geometry_coat_normal')]:
                if active_link(node.inputs[source]):
                    body += f'c.{target}={self.bsdf_normal(node, source)};'
            return body+'return c;', 'Closure'
        if node.type == 'HOLDOUT':
            if not self.holdout:
                self.fail(node, socket.name, 'holdout requires an entire evaluated material part')
            # The evaluated mesh carries is_holdout. Give non-camera rays
            # an absorbing closure rather than a reflective placeholder.
            return 'Closure c={};c.base_weight=0.;c.specular_weight=0.;return c;', 'Closure'
        if node.type == 'BSDF_DIFFUSE':
            roughness = node.inputs['Roughness']
            if self.engine == 'CYCLES' and (active_link(roughness) or roughness.default_value != 0):
                if not self.best_effort:
                    self.fail(node, 'Roughness', 'Cycles rough diffuse response is not translated')
                self.report(node, 'Roughness', 'Cycles rough diffuse response is not translated', 'EEVEE Lambert response')
            normal = self.bsdf_normal(node)
            color, rough = get('Color', 3), get('Roughness', 1)
            if self.record and not active_link(node.inputs['Normal']):
                self.record('diffuse', 'closure')
            return f'return Diffuse_BSDF({color},{rough},{normal});', 'Closure'
        if node.type == 'BSDF_TRANSLUCENT':
            normal = self.bsdf_normal(node)
            # At unit thin-sheet anisotropy the entire Lambert lobe transmits.
            return f'''Closure c={{}};c.specular_weight=0.;
c.geometry_thin_walled=true;c.subsurface_weight=1.;c.subsurface_scatter_anisotropy=1.;
c.subsurface_color={get("Color",3)};c.geometry_normal={normal};return c;''', 'Closure'
        if node.type == 'BSDF_TRANSPARENT':
            if self.projecting:
                # Shader to RGB observes coverage, before the transport backend
                # replaces a tinted null event by an index-matched sheet.
                return (f'float3 t=saturate({get("Color",3)});'
                        'return float4(0.,0.,0.,1.-dot(t,float3(1./3.)));', 'float4')
            self.report_transparent_shadows()
            color = node.inputs['Color']
            if self.additive:
                # Coverage T=1 makes every lobe in an Add Shader vanish.
                # Represent the transparent branch as a separate transmission
                # lobe so the other branch still contributes light.
                reason = 'additive transparency needs scattering and passthrough at the same point'
                if not self.best_effort:
                    self.fail(node, 'Color', reason)
                self.report(node, 'Color', reason,
                            'index-matched transmission retains the added shader but changes ray visibility and film alpha')
                return f'return Transparent_BSDF({get("Color",3)});', 'Transmission'
            if not active_link(color) and tuple(color.default_value[:3]) == (1., 1., 1.):
                # Coverage passthrough preserves the incoming ray permissions and
                # camera background, unlike a physical index-matched sheet.
                boundary = self.refraction_boundary or 'c.specular_weight=0.;'
                return 'Closure c={};c.base_weight=0.;c.geometry_opacity=0.;'+boundary+'return c;', 'Closure'
            reason = 'RGB Transparent source ray classification requires a tinted null event, which the surface API cannot express'
            if not self.best_effort:
                self.fail(node, 'Color', reason)
            self.report(node, 'Color', reason,
                        'RGB index-matched sheet; transmission visibility and lighting World after crossing')
            return f'return Transparent_BSDF({get("Color",3)});', 'Closure'
        if node.type == 'BLACKBODY':
            temperature = node.inputs['Temperature']
            if active_link(temperature) is None and temperature.default_value >= 800.:
                from .blackbody import blackbody
                color = blackbody(temperature.default_value)
                return f'return {self.numeric(color[:3])};', 3
            return f'return blackbody({get("Temperature",1)});',3
        if node.type == 'VECT_TRANSFORM' and not self.medium:
            source, target = node.convert_from, node.convert_to
            if 'LIGHT' in (source, target):
                self.fail(node, socket.name, 'no current light frame in a surface program')
            vector = get('Vector', 3)
            if source == target:
                return f'return {vector};', 3
            point = node.vector_type == 'POINT'
            normal = node.vector_type == 'NORMAL'
            body = f'float3 v={vector};'
            # Internally the world is Y-up, camera space looks down -Z,
            # and evaluated meshes retain Blender object-space axes.
            if source == 'WORLD' or (source == 'OBJECT' and not self.native_axes):
                body += 'v=float3(v.x,v.z,-v.y);'
            if source == 'OBJECT':
                if normal:
                    body += 'if(dot(v,v)>0.)v=object_normal_to_world(ctx,v);'
                else:
                    if point:
                        body += 'v-=world_to_object(ctx,float3(0.));'
                    # Recover magnitude from the inverse linear transform.
                    body += '''if(dot(v,v)>0.) {
    float3 d=object_direction_to_world(ctx,v);
    float scale=length(world_vector_to_object(ctx,d));
    v=scale>0.?d*(length(v)/scale):float3(0.);
}'''
            elif source == 'CAMERA':
                body += '''v.z=-v.z;
float3 origin=world_to_camera(float3(0.));'''
                if point:
                    body += 'v-=origin;'
                # The inverse of a camera rotation is its transpose.
                body += '''v=float3(dot(v,world_to_camera(float3(1.,0.,0.))-origin),
    dot(v,world_to_camera(float3(0.,1.,0.))-origin),
    dot(v,world_to_camera(float3(0.,0.,1.))-origin));'''
            if target == 'OBJECT':
                if normal:
                    body += 'if(dot(v,v)>0.)v=world_normal_to_object(ctx,v);'
                elif point:
                    body += 'v=world_to_object(ctx,v);'
                else:
                    body += 'v=world_vector_to_object(ctx,v);'
                body += f'v={self.object_axes("v")};'
            elif target == 'CAMERA':
                body += 'v=world_to_camera(v);'
                if not point:
                    body += 'v-=world_to_camera(float3(0.));'
                body += 'v.z=-v.z;'
            else:
                body += 'v=float3(v.x,-v.z,v.y);'
            if normal:
                body += 'if(dot(v,v)>0.)v=normalize(v);'
            return body + 'return v;', 3
        if node.type == 'NORMAL_MAP':
            tangent = node.space == 'TANGENT'
            if tangent:
                if self.available_attributes is not None and uv_attribute() not in self.available_attributes:
                    self.fail(node, socket.name, 'tangent Normal Map needs an exported active render UV')
                if self.native_axes and 'TANGENT' not in (self.available_attributes or ()):
                    self.fail(node, socket.name, 'no evaluated tangent frame for this UV map')
                if node.uv_map and uv_attribute(node.uv_map) not in self.active_uv_aliases:
                    self.fail(node, socket.name, 'only active render UV tangent Normal Map is translated')
            strength, color = get('Strength', 1), get('Color', 3)
            directx = node.convention == 'DIRECTX'
            if node.base == 'ORIGINAL':
                self.report(node, socket.name, 'pre-displacement frame is not available separately',
                            'use the evaluated surface frame')
            if tangent:
                if self.record and not directx:
                    self.record('normal_map', 'vector')
                if directx:
                    color = f'float3(0.,1.,0.)+({color})*float3(1.,-1.,1.)'
                return f'float3 n=Normal_Map({strength},{color},ctx);return float3(n.x,-n.z,n.y);',3
            # Legacy Blender encodings reverse both green and blue. Apply
            # the convention in texture space before the normal transform.
            legacy = node.space.startswith('BLENDER_')
            y, z = ('-1.' if directx != legacy else '1.'), ('-1.' if legacy else '1.')
            body = f'float3 v=(2.*({color})-1.)*float3(1.,{y},{z});'
            if node.space.endswith('OBJECT'):
                local = 'v' if self.native_axes else 'float3(v.x,v.z,-v.y)'
                body += f'if(dot(v,v)>0.)v=object_normal_to_world(ctx,{local});'
            else:
                body += 'v=float3(v.x,v.z,-v.y);'
            return body + f'''float3 n=normalize(ctx.NORMAL);
if(dot(v,v)>0.) {{
    float3 mapped=lerp(n,normalize(v)*(ctx.front_facing?1.:-1.),max(0.,{strength}));
    if(dot(mapped,mapped)>0.) n=normalize(mapped);
}}
return float3(n.x,-n.z,n.y);''', 3
        if node.type == 'FRESNEL':
            normal = get('Normal',3) if active_link(node.inputs['Normal']) else 'float3(ctx.NORMAL.x,-ctx.NORMAL.z,ctx.NORMAL.y)'
            return f'float3 n={normal};return Fresnel({get("IOR",1)},float3(n.x,n.z,-n.y),ctx);', 1
        if node.type == 'NEW_GEOMETRY':
            if socket.name == 'Backfacing':
                return 'return ctx.front_facing?0.:1.;',1
            fields = {'Position':'POSITION','Normal':'NORMAL','True Normal':'true_normal','Tangent':'TANGENT','Incoming':'incoming'}
            if socket.name in fields:
                field = fields[socket.name]
                derivatives = {'POSITION':('position_dx','position_dy'), 'NORMAL':('unperturbed_normal_dx','unperturbed_normal_dy'), 'incoming':('incoming_dx','incoming_dy')}
                expression = f'ctx.{field}'
                if field in derivatives:
                    x,y = derivatives[field]
                    expression += f'+ctx.{x}*off.x+ctx.{y}*off.y'
                return f'float3 p={expression};return float3(p.x,-p.z,p.y);', 3
            self.fail(node, socket.name, 'geometry output is not translated')
        if node.type == 'BSDF_PRINCIPLED':
            alpha = self.constant_input(node.inputs['Alpha'], self.frames)
            if alpha is None or alpha[0].default_value < 1.:
                self.report_transparent_shadows()
            # A Principled metal ignores its dielectric Specular IOR Level/Tint.
            # OpenPBR's specular weight also scales metal, so fractional metallic
            # graphs require an independently shaded dielectric/metal mixture.
            metallic = metallic_endpoint(node.inputs['Metallic'])
            distribution_issue = principled_distribution_issue(node, self.engine, metallic)
            if distribution_issue and (node.distribution not in ('GGX', 'MULTI_GGX') or not self.best_effort):
                self.fail(node, 'distribution', distribution_issue)
            body='Closure c={};\n'+'\n'.join(f'c.{target}={get(source,w)};' for source,target,w in PRINCIPLED_INPUTS)
            body+=f'\nc.specular_weight=2.*{get("Specular IOR Level",1)};c.geometry_thin_walled=({get("Thin Wall",1)}!=0.);'
            for source,target in [('Normal','geometry_normal'),('Coat Normal','geometry_coat_normal')]:
                if active_link(node.inputs[source]):
                    body += f'c.{target}={self.bsdf_normal(node, source)};'
            if active_link(node.inputs['Tangent']):
                body += f'{{float3 n={get("Tangent",3)};c.geometry_tangent=float3(n.x,n.z,-n.y);}}'
            if distribution_issue:
                self.report(node, 'distribution', distribution_issue, 'multiscatter-compensated GGX metal reflection')
            body += ('c.transmission_color=saturate(c.base_color);' if self.engine == 'EEVEE'
                     else 'c.transmission_color=max(c.base_color,float3(0.));')
            if self.refraction_boundary:
                body += self.refraction_boundary
            for name in PRINCIPLED_UNSUPPORTED:
                source=node.inputs[name]
                if nonzero_input(source):
                    if not self.best_effort:
                        self.fail(node,name,'this response is not translated yet')
                    self.report(node, name, 'this response is not translated yet', 'omit response; preserve other Principled sockets')
            subsurface=node.inputs['Subsurface Weight']
            if nonzero_input(subsurface):
                restriction=self.subsurface_transport_restriction()
                if not self.best_effort:
                    self.fail(node,'Subsurface Weight',restriction or 'native subsurface transport approximates Blender scattering')
                if restriction:
                    self.report(node,'Subsurface Weight',restriction,'omit subsurface; preserve other Principled sockets')
                else:
                    defaults_before = self.degradations
                    subsurface_body=f'c.subsurface_weight={get("Subsurface Weight",1)};c.subsurface_color=c.base_color;'
                    subsurface_body+=f'c.subsurface_radius={get("Subsurface Scale",1)};c.subsurface_radius_scale={get("Subsurface Radius",3)};'
                    if self.engine=='CYCLES':
                        subsurface_body+=f'c.subsurface_scatter_anisotropy={get("Subsurface Anisotropy",1)};'
                    if self.degradations != defaults_before:
                        self.report(node,'Subsurface Weight','subsurface numeric inputs required substitutions',
                                    'omit subsurface; preserve other Principled sockets')
                    else:
                        body+=subsurface_body
                        replacement = 'Keep weight, base colour and world-space RGB radii'
                        if self.engine == 'CYCLES' and node.subsurface_method == 'RANDOM_WALK_SKIN':
                            replacement += '. Path uses OpenPBR random walk with surface IOR instead of the Skin entry and radius model'
                        self.report(node,'Subsurface Weight',
                                f'Blender {self.engine}/{node.subsurface_method} subsurface transport is approximated',
                                replacement)
            if metallic is not None or self.projecting:
                if metallic == 1.:
                    body+='c.specular_weight=1.;c.specular_color=float3(1.);'
                if self.record and self.engine == 'CYCLES' and not self.refraction_boundary:
                    names = tuple(field for _, field, _ in PRINCIPLED_INPUTS)
                    names += ('specular_ior_level', 'geometry_thin_walled')
                    self.record('principled', 'closure', names, tuple(range(len(names))))
                return body+'return c;','Closure'
            body+='float metallic=c.base_metalness;Closure metal=c;metal.base_metalness=1.;metal.specular_weight=1.;metal.specular_color=float3(1.);c.base_metalness=0.;'
            body+='return blend(c,metal,metallic);'
            return body,'Blend'
        if node.type in ('BSDF_GLASS', 'BSDF_REFRACTION'):
            refraction = node.type == 'BSDF_REFRACTION'
            if refraction:
                reason = 'refraction without a Fresnel reflection lobe is not represented'
                if not self.best_effort:
                    self.fail(node, 'BSDF', reason)
                if (node, tuple(self.frames)) != self.refraction:
                    self.fail(node, 'BSDF', 'cannot lower Refraction without a shared solid interface for all lobes')
                self.report(node, 'BSDF', reason, 'GGX dielectric with the source transmission colour, roughness, IOR and normal')
            else:
                if node.distribution not in ('GGX', 'MULTI_GGX', 'BECKMANN'):
                    self.fail(node, 'distribution', f'{node.distribution} Glass is not translated')
                if node.distribution == 'BECKMANN' or (self.engine == 'CYCLES' and node.distribution == 'MULTI_GGX'):
                    model = {'BECKMANN':'Beckmann','MULTI_GGX':'Multiscatter GGX'}[node.distribution]
                    reason = (f'{model} Glass is not represented' if self.engine == 'CYCLES'
                              else f'EEVEE uses GGX for authored {model} Glass')
                    if self.best_effort:
                        self.report(node, 'distribution', reason, 'single-scatter GGX reflection/refraction')
                    elif self.engine == 'CYCLES':
                        self.fail(node, 'distribution', reason)
            normal = self.bsdf_normal(node)
            body = f'float3 tint=max({get("Color",3)},float3(0.));'
            if refraction:
                return (body + f'Closure c=Glass_BSDF(tint,{get("Roughness",1)},{get("IOR",1)},{normal},0.,1.);'
                        f'c.transmission_color={solid_tint("tint")};c.thin_film_weight=0.;return c;', 'Closure')
            body += f'Closure c=Glass_BSDF(tint,{get("Roughness",1)},{get("IOR",1)},{normal},{get("Thin Film Thickness",1)},{get("Thin Film IOR",1)});'
            body += f'c.transmission_color={solid_tint("tint")};'
            film = node.inputs['Thin Film Thickness']
            if not active_link(film) and film.default_value == 0.:
                # Preserve the authored exact off state in the lowered closure.
                # General float predicate proofs must allow GPU contraction/FTZ.
                body += 'c.thin_film_weight=0.;'
            return body+'return c;', 'Closure'
        if node.type == 'BSDF_METALLIC':
            reason = f'{node.distribution} Metallic with {node.fresnel_type} Fresnel is not represented'
            if not self.best_effort:
                self.fail(node, 'BSDF', reason)
            self.report(node, 'BSDF', reason,
                        'isotropic GGX metal matching normal reflectance, without edge tint, rotation or tangent')
            body = 'Closure c={};c.base_metalness=1.;'
            if node.fresnel_type == 'PHYSICAL_CONDUCTOR':
                # Fresnel power reflectance at normal incidence for n + ik.
                body += (f'float3 n=max(float3(0.),{get("IOR",3)});'
                         f'float3 k={get("Extinction",3)};'
                         'c.base_color=((n-1.)*(n-1.)+k*k)/((n+1.)*(n+1.)+k*k);')
            else:
                body += f'c.base_color={get("Base Color",3)};'
            body += f'c.specular_roughness={get("Roughness",1)};'
            if nonzero_input(node.inputs['Thin Film Thickness']):
                body += (f'c.thin_film_thickness=.001*({get("Thin Film Thickness",1)});'
                         f'c.thin_film_ior={get("Thin Film IOR",1)};'
                         'c.thin_film_weight=c.thin_film_thickness>0.?1.:0.;')
            if active_link(node.inputs['Normal']):
                body += f'c.geometry_normal={self.bsdf_normal(node)};'
            return body+'return c;', 'Closure'
        if node.type == 'BSDF_GLOSSY':
            if restriction := self.glossy_restriction(node):
                self.fail(node, *restriction)
            # OpenPBR has no constant-colour reflection: a dielectric whose IOR gives the colour's
            # brightest channel at normal incidence (specular_weight carries the rest of an HDR
            # colour), specular_color its hue; reflectance rises toward that hue at grazing angles.
            # Other distributions become GGX of the same roughness (EEVEE already renders GGX).
            approximation = 'constant-colour Glossy reflection'
            if self.engine == 'CYCLES' and node.distribution != 'GGX':
                approximation = f'{node.distribution} {approximation}'
            if not self.best_effort:
                self.fail(node, 'BSDF', f'{approximation} is not represented')
            if self.refraction_boundary:
                self.report(node, 'BSDF', f'{approximation} is not represented',
                            'GGX reflection with the source colour at normal incidence and the shared dielectric boundary')
                body = (f'Closure c={{}};c.base_color={get("Color",3)};c.base_metalness=1.;'
                        f'c.specular_roughness={get("Roughness",1)};'+self.refraction_boundary)
            else:
                self.report(node, 'BSDF', f'{approximation} is not represented',
                            'GGX reflection with OpenPBR dielectric Fresnel matching the colour at normal incidence')
                body = 'Closure c={};c.base_weight=0.;' + dielectric_reflection(get('Color',3), get('Roughness',1))
                if self.record and not active_link(node.inputs['Normal']):
                    self.record('glossy', 'closure')
            if active_link(node.inputs['Normal']):
                body += f'c.geometry_normal={self.bsdf_normal(node)};'
            return body+'return c;', 'Closure'
        if node.type == 'CURVE_RGB':
            curve=self.curve(node)
            args=',inputs,ctx' if curve in self.curve_lookup_names else ''
            black=node.mapping.black_level
            white=node.mapping.white_level
            if any(a==b for a,b in zip(black,white)):
                self.fail(node,'Color','singular curve black/white range')
            body=f'float3 original={get("Color",3)};float3 p=(original-{self.numeric(black)})/({self.numeric(white)}-{self.numeric(black)});'
            body+=f'p=float3({curve}_w(p.x{args}),{curve}_w(p.y{args}),{curve}_w(p.z{args}));'
            body+=f'float3 result=float3({curve}_x(p.x{args}),{curve}_y(p.y{args}),{curve}_z(p.z{args}));return lerp(original,result,{get("Fac",1)});'
            return body,3
        if node.type == 'BUMP':
            height=self.input(node.inputs['Height'],1)
            name=f'Bump_{self.lut_counter}'
            self.lut_counter+=1
            self.functions.append(f'''struct {name}:BumpHeight {{
ShadingContext context;Inputs parameters;float2 origin;
float evaluate(float2 delta) {{let ctx=context;let inputs=parameters;let off=origin+delta;return {height};}}
}};''')
            normal='ctx.NORMAL'
            if active_link(node.inputs['Normal']):
                normal=f'float3(({get("Normal",3)}).x,({get("Normal",3)}).z,-({get("Normal",3)}).y)'
            filter_width=get('Filter Width',1) if node.inputs.get('Filter Width') else '.1'
            return f'''{name} height={{}};height.context=ctx;height.parameters=inputs;height.origin=off;
float3 n=bump(height,{normal},ctx.position_dx,ctx.position_dy,{get('Strength',1)},{get('Distance',1)},{filter_width},{str(node.invert).lower()});
return float3(n.x,-n.z,n.y);''',3
        if node.type == 'EMISSION':
            color, strength = get('Color',3), get('Strength',1)
            if self.record:
                self.record('emission', 'closure')
            return f'Closure c={{}};c.base_weight=0.;c.specular_weight=0.;c.emission_color={color};c.emission_luminance={strength};return c;', 'Closure' if self.projecting else 'Emission'
        if node.type in ('ADD_SHADER', 'MIX_SHADER'):
            mix = ShaderMix.read(node)
            previous = self.additive
            self.additive = previous or mix.factor is None
            try:
                (first, left), (second, right) = (
                    self.shader_output(link.from_socket) if link is not None else (None, None)
                    for link in map(active_link, (mix.left, mix.right)))
            finally:
                self.additive = previous
            if first is None or second is None:
                if not self.best_effort:
                    self.fail(node, socket.name, 'unconnected shader mixture')
                self.report(node, socket.name, 'unconnected shader mixture input', 'black absorbing empty closure for the missing input; retain connected sibling')
            if self.projecting:
                a = self.reference(first) if first else 'float4(0.)'
                b = self.reference(second) if second else 'float4(0.)'
                if mix.factor is None:
                    return f'float4 sum={a}+{b};return float4(sum.rgb,saturate(sum.a));', 'float4'
                return f'return lerp({a},{b},saturate({self.input(mix.factor, 1)}));', 'float4'
            a = self.reference(first) if first else 'blender_empty_shader()'
            b = self.reference(second) if second else 'blender_empty_shader()'
            # A masked emitter has no scattering. Carry its radiance on the
            # transparent sheet instead of randomly absorbing half the paths
            # and doubling the throughput of every surviving crossing.
            if mix.factor is not None and {left, right} == {None, 'Emission'}:
                weight = f'saturate({self.input(mix.factor, 1)})'
                if first:
                    weight = f'1.-{weight}'
                return f'Closure c={a if first else b};c.emission_luminance*=({weight});return c;', 'Emission'
            if mix.factor is None and {left, right} == {'Transmission', 'Emission'}:
                sheet, light = (a, b) if left == 'Transmission' else (b, a)
                return (f'Closure c={sheet};Closure e={light};c.emission_color=e.emission_color;'
                        'c.emission_luminance=e.emission_luminance;return c;', 'Closure')
            expression = f'add({a},{b})' if mix.factor is None else f'blend({a},{b},{self.input(mix.factor, 1)})'
            if self.record and mix.factor is not None:
                self.record('blend', 'closure', order=(2,0,1))
            return f'return {expression};', 'Blend'
        self.fail(node, socket.name, f'{node.type} is not translated')

    def curve(self, node):
        """Resample Blender's evaluated curves, probing interpolation error.

        Include the source knots and their interval quarters in the probes so a
        narrow authored feature is not accepted just because a coarse grid misses it.
        """
        mapping=node.mapping
        mapping.update()
        knots=sorted({0.,1.,*(float(p.location.x) for curve in mapping.curves for p in curve.points)})
        lo,hi=knots[0],knots[-1]
        fixed=knots+[a+(b-a)*f for a,b in zip(knots,knots[1:]) for f in (.25,.5,.75)]
        cache={}
        def evaluate(x):
            if x not in cache:
                cache[x]=tuple(float(mapping.evaluate(curve,x)) for curve in mapping.curves)
            return cache[x]
        intervals=8
        tolerance=1./65536.  # Below a 16-bit unit-range channel code value.
        while True:
            table=[evaluate(lo+(hi-lo)*i/intervals) for i in range(intervals+1)]
            probes=fixed+[lo+(hi-lo)*(i+f)/intervals for i in range(intervals) for f in (.25,.5,.75)]
            error=0.
            for x in probes:
                position=(x-lo)/(hi-lo)*intervals
                index=max(0,min(intervals-1,int(position)))
                fraction=position-index
                error=max(error,*(abs(a*(1.-fraction)+b*fraction-c) for a,b,c in zip(table[index],table[index+1],evaluate(x))))
            if error<=tolerance:
                break
            if intervals>=4096:
                self.fail(node,'Color','curve cannot meet the export interpolation error bound')
            intervals*=2
        name=f'curve_{self.lut_counter}'
        self.lut_counter+=1
        left=tuple((a-b)/(hi-lo) for a,b in zip(table[0],evaluate(lo-(hi-lo))))
        right=tuple((a-b)/(hi-lo) for a,b in zip(evaluate(hi+(hi-lo)),table[-1]))
        if self.curve_input is not None:
            if not self.best_effort:
                self.fail(node,'Color','curve lookup baking requires best effort')
            image=self.curve_input([row*4 if len(row)==1 else row for row in table])
            field=name+'_image'
            self.inputs[field]={'image':image['image']}
            self.curve_lookup_names.add(name)
            self.report(node,'Color','explicit curve value-field bake',image['replacement'])
            self.curve_bakes.append(dict(node=node.name,kind='curve transfer function',domain=[lo,hi],**image))
            low, high = self.numeric(lo), self.numeric(hi)
            span = self.numeric(hi-lo)
            self.functions.append(f'''float4 {name}_lookup(float x,Inputs inputs,ShadingContext ctx) {{
float2 uv=float2(((x-({low}))/{span}*{intervals}.+0.5)/{intervals+1}.,0.5);
return blender_image(inputs.{field},uv,uv,uv,ctx)*{self.numeric(image['scale'])}+{self.numeric(image['offset'])};
}}''')
            for channel,suffix in enumerate('xyzw'[:len(mapping.curves)]):
                self.functions.append(f'''float {name}_{suffix}(float x,Inputs inputs,ShadingContext ctx) {{
if(x<{low}) return {self.numeric(table[0][channel])}+(x-({low}))*{self.numeric(left[channel])};
if(x>{high}) return {self.numeric(table[-1][channel])}+(x-({high}))*{self.numeric(right[channel])};
return {name}_lookup(x,inputs,ctx).{suffix};
}}''')
            return name
        # Keep the validated table/grid, projected to the channel the caller needs.
        self.curve_lookup_names.add(name)
        low, high = self.numeric(lo), self.numeric(hi)
        for channel, suffix in enumerate('xyzw'[:len(mapping.curves)]):
            segments = []
            def segment(first, last):
                # The two errors add to at most the established curve export bound.
                budget = max(0., tolerance-error)
                deviation = max(abs(table[i][channel] -
                                    (table[first][channel] + (table[last][channel]-table[first][channel])*(i-first)/(last-first)))
                                for i in range(first,last+1))
                if last-first == 1 or deviation <= budget:
                    start = lo+(hi-lo)*first/intervals
                    inverse = intervals/((hi-lo)*(last-first))
                    segments.append([start, inverse, table[first][channel], table[last][channel]])
                    return
                middle = (first+last)//2
                segment(first, middle)
                segment(middle, last)
            segment(0, intervals)
            if len(segments) <= 2:
                # Avoid a buffer lookup for linear or constant channels.
                def interpolate(row):
                    start, inverse, a, b = map(self.numeric, row)
                    return f'lerp({a},{b},(x-{start})*{inverse})'
                interior = f'return {interpolate(segments[0])};'
                if len(segments) == 2:
                    interior = f'if(x>={self.numeric(segments[1][0])}) return {interpolate(segments[1])}; ' + interior
            else:
                field = f'{name}_{suffix}_segments'
                self.field_types[field] = 'FloatGrid'
                self.inputs[field] = {'grid': {'type': 'f32', 'dims': [4, len(segments), 1],
                                              'data': [finite_number(v) for row in segments for v in row]}}
                interior = f'return curve_segments(inputs.{field},x);'
            self.functions.append(f"""float {name}_{suffix}(float x,Inputs inputs,ShadingContext ctx) {{
    if(x<{low}) return {self.numeric(table[0][channel])}+(x-{low})*{self.numeric(left[channel])};
    if(x>{high}) return {self.numeric(table[-1][channel])}+(x-{high})*{self.numeric(right[channel])};
    {interior}
}}""")
        return name

    def validate_graph(self, root):
        """Check source dependency cycles before unsupported-feature substitution."""
        done, active = set(), set()
        def visit(node):
            key = node.as_pointer()
            if key in active:
                raise InvalidMaterial(f'material {self.material.name!r}: {node.name!r}: cyclic graph')
            if key in done:
                return
            active.add(key)
            if node.type == 'GROUP' and node.node_tree is not None:
                for output in node.node_tree.nodes:
                    if output.type == 'GROUP_OUTPUT' and output.is_active_output:
                        visit(output)
            for socket in node.inputs:
                if not getattr(socket, 'is_unavailable', False):
                    for link in socket.links:
                        if not link.is_muted:
                            visit(link.from_node)
            active.remove(key)
            done.add(key)
        visit(root)

    def compile(self):
        if not self.material.use_nodes:
            if not self.best_effort:
                raise UnsupportedMaterial(f'material {self.material.name!r}: nodes are required')
            self.report(self.material, 'Surface', 'material has no node graph', 'viewport diffuse surface')
            self.functions.append('Closure viewport(ShadingContext ctx,Inputs inputs,float2 off) {'
                                  f"Closure c={{}};c.base_color={self.numeric(self.material.diffuse_color[:3], key='viewport_color')};"
                                  'c.specular_weight=0.;return c;}')
            return self.finish('viewport', 'Closure')
        output = self.material.node_tree.get_output_node(self.engine)
        if output is not None:
            self.validate_graph(output)
        surface_link = active_link(output.inputs['Surface']) if output is not None else None
        if surface_link is None:
            if not self.best_effort:
                raise UnsupportedMaterial(f'material {self.material.name!r}: no active surface output')
            self.report(output or self.material, 'Surface', 'no active surface output',
                        'empty transparent surface; no volume transport exported')
            self.functions.append('Closure empty(ShadingContext ctx,Inputs inputs,float2 off) {'
                                  'Closure c={};c.base_weight=0.;c.specular_weight=0.;'
                                  'c.geometry_opacity=0.;return c;}')
            return self.finish('empty', 'Closure')
        from .volume import empty_volume
        for channel in ('Volume', 'Displacement'):
            if channel == 'Volume' and (self.separate_volume or empty_volume(output.inputs[channel])):
                continue
            if active_link(output.inputs[channel]):
                if not self.best_effort:
                    self.fail(output, channel, 'only surface graphs are translated')
                reason = ('mixed volumes require a closed, consistently wound part without displacement in a final render'
                          if channel == 'Volume' else 'displacement is unsupported')
                self.report(output, channel, reason,
                            f'omit {channel.lower()}; preserve surface')
        self.preview_inputs(output)
        if self.best_effort:
            self.prepare_surface(output.inputs['Surface'])
        # Hair is a distinct surface return type, valid only for strands and
        # never as one branch of an ordinary surface Closure/Blend.
        node = surface_link.from_node
        if (node.type == 'BSDF_HAIR_PRINCIPLED' and not node.mute
                and node.model == 'CHIANG' and node.parametrization == 'COLOR'
                and '_VORK_0_HAIR_COORDINATES' in (self.available_attributes or ())):
            return self.direct_hair(node)
        root, result = self.shader_output(surface_link.from_socket)
        return self.finish(root, 'Blend' if result == 'Blend' else 'Closure')

    def shader_output(self, socket):
        """Blender converts numeric links at shader inputs to unit emission."""
        try:
            name, kind = self.output(socket)
        except UnsupportedMaterial as error:
            if not self.best_effort or socket.type == 'SHADER':
                raise
            # An implicit emission has no numeric destination socket whose
            # default we could use. Substitute only this leaf of the mixture.
            expression, reason = self.try_bake(socket, 3, socket, str(error))
            name = f'implicit_{len(self.functions)}'
            if expression is None:
                self.report(socket.node, socket.name, reason, 'diffuse surface using viewport colour')
                base = self.numeric(self.material.diffuse_color[:3], key='viewport_color')
                kind = 'Closure'
                body = f'Closure c={{}};c.base_color={base};c.specular_weight=0.;return c;'
                ty = kind
            else:
                kind, ty = 3, 'float3'
                body = f'return {expression};'
            self.functions.append(f'{ty} {name}(ShadingContext ctx,Inputs inputs,float2 off) {{{body}}}')
        if self.projecting:
            # Project leaves before blending. Forwarding nodes already preserve
            # the result type through the ordinary group and reroute walker.
            if kind == 'float4':
                return name, kind
            call = self.reference(name)
            if kind == 'Closure':
                body = f"""Closure c={call};
float3 n=dot(c.geometry_normal,c.geometry_normal)>0. ? normalize(c.geometry_normal) : ctx.NORMAL;
float facing=saturate(abs(dot(n,ctx.incoming)));
float3 tint=lerp(c.base_color,c.subsurface_color,c.subsurface_weight);
float3 color=c.emission_color*c.emission_luminance+tint*c.base_weight*facing;
return float4(color*c.geometry_opacity,c.geometry_opacity);"""
            else:
                body = f'return float4({convert(call, kind, 3)},1.);'
            wrapper = f'projected_{len(self.functions)}'
            self.functions.append(f'float4 {wrapper}(ShadingContext ctx,Inputs inputs,float2 off) {{{body}}}')
            return wrapper, 'float4'
        if kind in ('Closure', 'Blend', 'Transmission', 'Emission'):
            return name, kind
        color = convert(self.reference(name), kind, 3)
        wrapper = f'implicit_emission_{len(self.functions)}'
        self.functions.append(
            f'Closure {wrapper}(ShadingContext ctx,Inputs inputs,float2 off) {{'
            'Closure c={};c.base_weight=0.;c.specular_weight=0.;'
            f'c.emission_color={color};c.emission_luminance=1.;return c;}}')
        return wrapper, 'Emission'

    def strand_random(self):
        # Curves expose the authored strand as primitive_id across all segments.
        self.uses_sampling = True
        return 'float(pixel_hash(ctx.primitive_id+1u)>>8u)*(1./16777216.)'

    def direct_hair(self, node):
        color = self.input(node.inputs['Color'], 3)
        rough, radial, coat, ior, offset, variation = (
            self.input(node.inputs[name], 1) for name in
            ('Roughness', 'Radial Roughness', 'Coat', 'IOR', 'Offset', 'Random Roughness'))
        random = (self.input(node.inputs['Random'], 1) if active_link(node.inputs['Random'])
                  else self.strand_random())
        entry = f"""
Hair surface(ShadingContext ctx, Inputs inputs) {{
    float2 off=float2(0.);
    float factor=1.+(2.*saturate({random})-1.)*saturate({variation});
    var h=principled_hair({color},saturate(({rough})*factor),saturate(({radial})*factor),
                          {coat},{ior},{offset});
    h.scattering=true;
    return h;
}}
"""
        return 'import std.hair_bsdf;\n' + self.module_source(entry), self.inputs

    def finish(self, root, result):
        entry = f'\n{result} surface(ShadingContext ctx,Inputs inputs) {{return {root}(ctx,inputs,float2(0.));}}\n'
        return self.module_source(entry, root), self.inputs

    def module_source(self, entry, root=None):
        fields = ''.join(f'{self.field_types.get(field) or ("Attribute<float2>" if field.startswith("uv_") else "Image")} {field};'
                         for field in self.inputs)
        source = 'import vork;import std.color;import blender.vector;import blender.texture_coordinate;import blender.color;import blender.nodes;\n'
        if self.uses_sampling:
            source += 'import vork_sampling;\n'
        if self.uses_procedurals:
            source += 'import blender.procedurals;\n'
        source += f'struct Inputs {{{fields}}};\n' + PRELUDE
        # Helpers such as bump callbacks start independent evaluations.
        functions = Template('\n'.join(self.functions) + entry)
        roots = functions.get_identifiers()
        if root in self.steps and root not in roots:
            roots.append(root)
        source += functions.substitute({name: f'{name}(ctx,inputs,off)' for name in roots})
        return source + '\n'.join(self.evaluator(name) for name in roots)
