import hw3_common;

struct ray_intersect_output {
    float t_min;
    float3 normal;
    int shape_index;
    float3 hit_pos;
    float3 b;
    float3 min_principal;
    float3 max_principal;
    uint3 tri_vertices;
};

struct scene_info {
    int num_shapes;
    StructuredBuffer<Shape> shapes;
    StructuredBuffer<Sphere> spheres;
    StructuredBuffer<TriangleMesh> meshes;
    StructuredBuffer<float3> vertices;
    StructuredBuffer<float3> vertex_normals;
    StructuredBuffer<uint3> triangles;
    StructuredBuffer<BVHNode> bvh_nodes;
    StructuredBuffer<PointLight> lights;
    int num_lights;
    int max_depth;
    StructuredBuffer<float3> min_principal_directions;
    StructuredBuffer<float3> max_principal_directions;
    Texture2D<float4> Kd_texture;
    Texture2D<float4> hatching_texture;
    SamplerState Kd_sampler;
    StructuredBuffer<float2> vertex_uvs;
};

[shader("compute")]
[numthreads(8, 8, 1)]
void compute_main(uint2 tid: SV_DispatchThreadID,
                  uniform float3 background,
                  uniform Camera camera,
                  StructuredBuffer<Shape> shapes,
                  uniform int num_shapes,
                  StructuredBuffer<Sphere> spheres,
                  StructuredBuffer<TriangleMesh> meshes,
                  StructuredBuffer<float3> vertices,
                  StructuredBuffer<float3> vertex_normals,
                  StructuredBuffer<uint3> triangles,
                  StructuredBuffer<BVHNode> bvh_nodes,
                  StructuredBuffer<PointLight> lights,
                  uniform int num_lights,
                  uniform int max_depth,
                  RWTexture2D<float4> image,
                  RWStructuredBuffer<float> depth_buffer,
                  RWStructuredBuffer<float> curvature_buffer,
                  StructuredBuffer<float3> min_principal_directions,
                  StructuredBuffer<float3> max_principal_directions,
                  Texture2D<float4> Kd_texture,
                  Texture2D<float4> hatching_texture,
                  SamplerState Kd_sampler,
                  StructuredBuffer<float2> vertex_uvs) {
    uint width, height;
    image.GetDimensions(width, height);
    if (tid.x >= width || tid.y >= height) {
        return;
    }

    scene_info scene;
    scene.num_shapes = num_shapes;
    scene.shapes = shapes;
    scene.spheres = spheres;
    scene.meshes = meshes;
    scene.vertices = vertices;
    scene.vertex_normals = vertex_normals;
    scene.triangles = triangles;
    scene.bvh_nodes = bvh_nodes;
    scene.lights = lights;
    scene.num_lights = num_lights;
    scene.max_depth = max_depth;
    scene.min_principal_directions = min_principal_directions;
    scene.max_principal_directions = max_principal_directions;
    scene.Kd_texture = Kd_texture;
    scene.hatching_texture = hatching_texture;
    scene.Kd_sampler = Kd_sampler;
    scene.vertex_uvs = vertex_uvs;

    depth_buffer[tid.x * height + tid.y] = 0xffffffff;
    curvature_buffer[tid.x * height + tid.y] = 0xffffffff;
    float plane_width = tan(radians(camera.fov_x) / 2.0);

    float2 p = float2(tid.x + 0.5, tid.y + 0.5);
    float half_width = float(width) / 2;
    float half_height = float(height) / 2;
    float a = float(width) / float(height);

    p.x = plane_width * (p.x - half_width) / half_width;
    p.y = (plane_width / a) * -(p.y - half_height) / half_height;

    float3 o = xform_pt(camera.cam_to_world, float3(0.0, 0.0, 0.0));

    float3 d = normalize(float3(p.x, p.y, -1.0));
    d = normalize(xform_vec(camera.cam_to_world, d));
    bool found_any_shape = false;
    float3 throughput = float3(1.0);
    float3 color = float3(0.0);

    for (int bounce_index = 0; bounce_index < scene.max_depth; bounce_index++) {
        float3 contribution = float3(0.0);
        ray_intersect_output hit;

        bool found_shape = ray_intersects_shape_bvh(scene, d, o, hit);

        if (found_shape) {
            found_any_shape = true;
            // outline method #1: use the variations in image depth
            depth_buffer[tid.x * height + tid.y] = -hit.hit_pos.z;
            contribution = get_color_on_shape_bvh(scene, hit, o, depth_buffer, curvature_buffer, tid, height);
        }
        else contribution = background;
        // contribution = abs(hit.max_principal);
        // if (abs(dot(hit.max_principal, hit.hit_pos)) % 1 < 0.4) contribution *= 0;
        // else if (abs(dot(hit.min_principal, hit.hit_pos)) % 1 < 0.4) contribution *= -1;

        color += throughput * contribution;
        if (found_shape) {
            d = d - 2 * (dot(d, hit.normal) * hit.normal);
            o = hit.hit_pos;

            throughput *= scene.shapes[hit.shape_index].Kr;
            if (throughput.x + throughput.y + throughput.z <= 0) break;
        }
        else break;
    }

    if (found_any_shape) image[tid] = float4(color, 1);
    else image[tid] = float4(background, 1.0);
}

bool ray_intersects_shape_bvh(scene_info scene,
                              float3 d, float3 o,
                              out ray_intersect_output output) {
    bool found_shape = false;
    output.t_min = float.maxValue;
    output.normal = float3(1);
    output.shape_index = -1;
    output.hit_pos = float3(0);
    output.b = float3(0);
    output.min_principal = float3(0);
    output.max_principal = float3(0);
    output.tri_vertices = uint3(0);

    for (int i = 0; i < scene.num_shapes; i++) {
        Shape shape = scene.shapes[i];

        float3 o_t = xform_pt(shape.world_to_obj, o);
        float3 d_t = xform_vec(shape.world_to_obj, d);

        // new in 3.5: shape can be a sphere or a triangle mesh
        if (shape.type == ShapeType.Sphere) {
            Sphere sphere = scene.spheres[shape.index];

            float3 x_c = sphere.center;
            float r = sphere.radius;

            float2 t;
            float t_intersect = float.maxValue;
            float coeff_2 = d_t.x * d_t.x + d_t.y * d_t.y + d_t.z * d_t.z;
            float coeff_1 = -2 * (d_t.x * x_c.x + d_t.y * x_c.y + d_t.z * x_c.z)
            + 2 * dot(o_t, d_t);
            float coeff_0 = x_c.x * x_c.x + x_c.y * x_c.y + x_c.z * x_c.z - r * r
            + dot(o_t, o_t) - 2 * dot(o_t, x_c);

            if (!solve_quadratic(coeff_2, coeff_1, coeff_0, t)) continue;

            if (t.x > EPSILON && (t.x < t.y || t.y < EPSILON)) t_intersect = t.x;
            else if (t.y > EPSILON && (t.y < t.x || t.x < EPSILON)) t_intersect = t.y;

            if (t_intersect < output.t_min) {
                output.t_min = t_intersect;
                output.shape_index = i;
                float3 normal = normalize(o_t + output.t_min * d_t - sphere.center);
                float3x3 world_to_obj_3x3 = float3x3(shape.world_to_obj);
                output.normal = normalize(mul(transpose(world_to_obj_3x3), normal));
                found_shape = true;
                output.hit_pos = xform_pt(shape.obj_to_world, o_t + output.t_min * d_t);
            }
        }
        else if (shape.type == ShapeType.TriangleMesh) {
            TriangleMesh mesh = scene.meshes[shape.index];

            float3 b;
            float t;
            float t_intersect = float.maxValue;

            // new in 3.6: instead of looping through each triangle in mesh,
            // use the BVH to find relevant triangles
            int bvh_index = mesh.bvh_root_index;
            // the root's skip pointer is set to the "end" of the flattened BVH array
            int end_index = scene.bvh_nodes[bvh_index].next_index;
            BVHNode cur_node;
            while (bvh_index < end_index) {
                cur_node = scene.bvh_nodes[bvh_index];
                bool intersects = intersect_aabb(cur_node.bbox_min, cur_node.bbox_max,
                                                 o_t, d_t, EPSILON, output.t_min);

                if (!intersects) {
                    // if we don't intersect, go to the node designated by this node's skip pointer
                    bvh_index = cur_node.next_index;
                    continue;
                }
                // if we do intersect, move forward 1 index in the flattened DFS order
                else bvh_index++;

                // if we hit a leaf node, it has triangles which we can check for intersection with
                // note that one ray can hit multiple leaf nodes,
                // which is why we don't exit early even if we hit a leaf node
                if (cur_node.is_leaf) {
                    for (int j = cur_node.triangle_begin; j < cur_node.triangle_end; j++) {
                        uint3 tri = scene.triangles[j] + mesh.vertex_offset;

                        // get vertices
                        float3 p0 = scene.vertices[tri.x];
                        float3 p1 = scene.vertices[tri.y];
                        float3 p2 = scene.vertices[tri.z];

                        if (!intersect_tri(p0, p1, p2, o_t, d_t, EPSILON, output.t_min, b, t)) continue;
                        t_intersect = t;

                        if (t_intersect < output.t_min) {
                            output.t_min = t_intersect;
                            output.shape_index = i;
                            output.b = b;

                            // Compute the triangle normal, then transform it
                            // from object space to world space.
                            // We can get the normal vectors from the buffer given to us
                            float3 n0 = scene.vertex_normals[tri.x];
                            float3 n1 = scene.vertex_normals[tri.y];
                            float3 n2 = scene.vertex_normals[tri.z];

                            float3 normal = normalize(b[0] * n0 + b[1] * n1 + b[2] * n2);
                            float3x3 world_to_obj_3x3 = float3x3(shape.world_to_obj);
                            float3x3 obj_to_world_3x3 = float3x3(shape.obj_to_world);
                            output.normal = normalize(mul(transpose(world_to_obj_3x3), normal));
                            found_shape = true;
                            output.hit_pos = xform_pt(shape.obj_to_world, o_t + output.t_min * d_t);

                            // use barycentric coordinates to interpolate the
                            // minimum/maximum principals at this position
                            float3 m0 = scene.min_principal_directions[tri.x];
                            float3 m1 = scene.min_principal_directions[tri.y];
                            float3 m2 = scene.min_principal_directions[tri.z];

                            float3 x0 = scene.max_principal_directions[tri.x];
                            float3 x1 = scene.max_principal_directions[tri.y];
                            float3 x2 = scene.max_principal_directions[tri.z];

                            if (dot(m0, m1) < 0) m1 *= -1;
                            if (dot(m0, m2) < 0) m2 *= -1;

                            if (dot(x0, x1) < 0) x1 *= -1;
                            if (dot(x0, x2) < 0) x2 *= -1;

                            float3 min_vector = b[0] * m0 + b[1] * m1 + b[2] * m2;
                            min_vector = mul(obj_to_world_3x3, min_vector);
                            output.min_principal = normalize(min_vector - dot(min_vector, output.normal) * output.normal);

                            float3 max_vector = b[0] * x0 + b[1] * x1 + b[2] * x2;
                            max_vector = mul(obj_to_world_3x3, max_vector);
                            output.max_principal = normalize(max_vector - dot(max_vector, output.normal) * output.normal);

                            output.tri_vertices = tri;
                        }
                    }
                }
            }
        }
    }
    return found_shape;
}

float3 get_color_on_shape_bvh(scene_info scene,
                              ray_intersect_output hit,
                              float3 camera_vec,
                              RWStructuredBuffer<float> depth_buffer,
                              RWStructuredBuffer<float> curvature_buffer,
                              uint2 tid, uint height) {
    float3 color = float3(0);
    float3 b = hit.b;
    float2 uv0 = scene.vertex_uvs[hit.tri_vertices[0]];
    float2 uv1 = scene.vertex_uvs[hit.tri_vertices[1]];
    float2 uv2 = scene.vertex_uvs[hit.tri_vertices[2]];
    float2 uv = uv0 * b[0] + uv1 * b[1] + uv2 * b[2];
    float3 Kd = scene.Kd_texture.Sample(scene.Kd_sampler, uv).rgb;
    

    bool is_in_shadow = true;

    // do lighting
    for (int i = 0; i < scene.num_lights; i++) {
        PointLight light = scene.lights[i];
        // Shoot a ray from the light toward the surface point, as in hw3_2.
        // The intersection routine handles transforming this world-space ray
        // into each sphere's object space.
        float3 d_light = normalize(hit.hit_pos - light.position);
        float3 v = normalize(camera_vec - hit.hit_pos);

        // if (dot(hit.normal, v) < 0.3) return float3(0, 0, 0);

        // outline method #2: use the light in Lambertian shading model
        curvature_buffer[tid.x * height + tid.y] = dot(hit.normal, v);

        ray_intersect_output light_hit;
        bool light_hit_shape = ray_intersects_shape_bvh(scene, d_light, light.position, light_hit);
        if (light_hit_shape && dot(light_hit.hit_pos - hit.hit_pos, light_hit.hit_pos - hit.hit_pos) < EPSILON * EPSILON) {
            // float3 Kd = scene.shapes[hit.shape_index].Kd;

            // // reflectance = Kdmax(n dot l, 0)
            // color += Kd * light_color * max(dot(hit.normal, -d_light), 0);
            is_in_shadow = false;
        }

        float3 light_color = normalize(light.intensity);
        // color += get_cel_color(-d_light, v, light_color, hit.normal, Kd, float3(0.4), 64) / scene.num_lights;
        color += Kd;
    }
    if (is_in_shadow) {
        // return float3(0, 1, 0);
        color *= sample_curvature_stripes_uv(uv * 3, hit, scene);
    }
    return color;
    // return abs(hit.min_principal); // <--- enable this for cool tie-dye like effect
}

float3 sample_curvature_stripes_uv(float2 uv, ray_intersect_output hit, scene_info scene) {
    float2 p_grid = uv;
    float2 f = frac(p_grid);
    float2 s = f * f * (3.0 - 2.0 * f);

    float2 dir_u = uv * hit.max_principal.xy;      // along max curvature
    float2 dir_v = float2(-dir_u.y, dir_u.x); // perpendicular (90 deg)

    float3 accum = float3(0.0);
    float total_weight = 0.0;

    for (int dy = 0; dy <= 1; dy++) {
        float wy = (dy == 0) ? (1.0 - s.y) : s.y;
        for (int dx = 0; dx <= 1; dx++) {
            float wx = (dx == 0) ? (1.0 - s.x) : s.x;

            float w = wx * wy;
            w = w * w;

            float2 offset = (f - float2(dx, dy));

            // Horizontal stripes in Kd_texture (swap dir_u / dir_v for vertical)
            float2 tex_uv = float2(
                dot(offset, dir_u),
                dot(offset, dir_v)
            );

            accum += scene.hatching_texture.SampleLevel(scene.Kd_sampler, tex_uv, 0).rgb * w;
            total_weight += w;
        }
    }

    return accum / max(total_weight, 1e-6);
}

float3 get_cel_color(float3 l, float3 v, float3 E, float3 n, float3 Kd, float3 Ks, float exponent) {

    // constants
    float ambient_amount = 0.0;
    float diffuse_threshold = 0;
    float rim_threshold = 0.7;
    float rim_exponent = 0.1;
    float specular_threshold = 0.99;

    // ambient
    float3 Ca = ambient_amount * Kd;

    // diffuse
    float diffuse_amount = dot(n, l);
    float3 Cd = (Kd * E) * (diffuse_amount > diffuse_threshold ? 1 : 0);

    // specular
    float3 r = reflect(-l, n);
    float3 Cs = float3(0);
    float specular_amount = dot(r, v);
    if (dot(n, l) > 0) Cs = (Ks * E) * pow(specular_amount > specular_threshold ? 1 : 0, exponent);

    // rim lighting
    float rim_amount = 1 - dot(v, n);
    float rim_intensity = pow(dot(n, l), rim_exponent);
    float3 Cr = float3(0);

    if (rim_amount * rim_intensity > rim_threshold && diffuse_amount > diffuse_threshold) Cr = (Ks * E);

    // float3 C = Cr;
    float3 C = Ca + Cd + Cs + Cr;
    return C;
}

[shader("compute")]
[numthreads(8, 8, 1)]
void outline(uint2 tid: SV_DispatchThreadID,
             RWStructuredBuffer<float> depth_buffer,
             RWStructuredBuffer<float> curvature_buffer,
             RWTexture2D<float4> image) {
    uint width, height;

    int neighbor_offset = 1;
    float depth_diff_threshold = 0.4;
    float curvature_threshold = 0.25;
    image.GetDimensions(width, height);
    if (tid.x >= width || tid.y >= height) {
        return;
    }
    uint flat_position = tid.x * height + tid.y;
    float depth = depth_buffer[flat_position];

    bool has_left_neighbor = tid.x >= neighbor_offset;
    bool has_right_neighbor = tid.x < width - neighbor_offset;
    bool has_bottom_neighbor = tid.y >= neighbor_offset;
    bool has_top_neighbor = tid.y < height - neighbor_offset;
    bool4 neighbors = bool4(has_left_neighbor, has_right_neighbor, has_bottom_neighbor, has_top_neighbor);

    bool draw_outline = false;

    // we do 2 checks - one for suggestive contours, then another for variations in image depth
    // if either check is true, then we draw the outline
    if (check_curvature_buffer(curvature_buffer, curvature_threshold, flat_position)) draw_outline = true;
    else if (check_depth_buffer(1, depth_buffer, depth_diff_threshold, depth, flat_position, height, neighbors) &&
             check_depth_buffer(2, depth_buffer, depth_diff_threshold, depth, flat_position, height, neighbors))
    draw_outline = true;
    if (draw_outline) image[tid] = float4(0, 0, 0, 1);

    // image[tid] = float4(depth / 10, depth / 10, depth / 10, 1);
}

// this one checks suggestive contours
bool check_curvature_buffer(RWStructuredBuffer<float> curvatureBuffer, float curvature_threshold, uint flat_position) {
    bool draw_outline = false;
    if (curvatureBuffer[flat_position] < curvature_threshold) draw_outline = true;
    return false;
}


// and this one checks variations in image depth
bool check_depth_buffer(int neighbor_offset, RWStructuredBuffer<float> depth_buffer, float depth_diff_threshold, float depth, uint flat_position, uint height, bool4 neighbors) {
    bool draw_outline = false;
    if (neighbors.x && abs(depth - depth_buffer[flat_position - neighbor_offset * height]) > depth_diff_threshold) draw_outline = true;
    else if (neighbors.y && abs(depth - depth_buffer[flat_position + neighbor_offset * height]) > depth_diff_threshold) draw_outline = true;
    else if (neighbors.z && abs(depth - depth_buffer[flat_position - neighbor_offset]) > depth_diff_threshold) draw_outline = true;
    else if (neighbors.w && abs(depth - depth_buffer[flat_position + neighbor_offset]) > depth_diff_threshold) draw_outline = true;

    return draw_outline;
}

[shader("compute")]
[numthreads(8, 8, 1)]
void halftone(uint2 tid: SV_DispatchThreadID,
             RWStructuredBuffer<float> depth_buffer,
             RWStructuredBuffer<float> curvature_buffer,
             RWTexture2D<float4> image) {
    uint width, height;

    image.GetDimensions(width, height);
    if (tid.x >= width || tid.y >= height) {
        return;
    }
    
    float4 color = image[tid]; 
    if(tid.x % 2 == 0 && tid.y % 2 == 0){
        color = float4(0,1,0,1); 
    }

    image[tid] = color; 
}