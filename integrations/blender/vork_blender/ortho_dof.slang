// SPDX-License-Identifier: GPL-3.0-or-later
// Blender orthographic aperture using vork's authored camera API.
import vork;
import vork_sampling;

enum SensorFit { Auto, Horizontal, Vertical };

struct Inputs {
    SensorFit fit = SensorFit.Auto;
    float ortho_scale = 6.;
    float2 shift = float2(0.);
    float clip_start = .1;
    float clip_end = 1000.;
    bool use_dof = false;
    float focus_distance = 10.;
    float aperture_fstop = 2.8;
    uint aperture_blades = 0;
    float aperture_rotation = 0.;
    float aperture_ratio = 1.;
};

CameraRay camera(CameraContext ctx, Inputs i) {
    let aspect = ctx.film_size.x / ctx.film_size.y;
    let span = i.fit == SensorFit.Horizontal ? aspect : i.fit == SensorFit.Vertical ? 1. : max(aspect, 1.);
    let film = (ctx.uv - float2(.5)) * float2(aspect, -1.) * (i.ortho_scale / span) + i.shift * i.ortho_scale;
    CameraRay ray;
    ray.origin = ctx.origin + film.x * ctx.right + film.y * ctx.up;
    ray.direction = ctx.forward;
    if (i.use_dof) {
        // Blender's orthographic radius is in scene units and independent of lens length.
        let aperture = float4(float(i.aperture_blades), i.aperture_rotation, i.aperture_ratio, 0.);
        let lens = aperture_point(polar_disk(ctx.lens_sample), aperture) / (2. * i.aperture_fstop);
        let offset = lens.x * ctx.right + lens.y * ctx.up;
        ray.origin += offset;
        let focus = ctx.focus_distance >= 0. ? ctx.focus_distance : i.focus_distance;
        ray.direction = normalize(ctx.forward * focus - offset);
    }
    let cosine = dot(ray.direction, ctx.forward);
    ray.t_min = i.clip_start / cosine;
    ray.t_max = ray.t_min + (i.clip_end - i.clip_start);
    return ray;
}
