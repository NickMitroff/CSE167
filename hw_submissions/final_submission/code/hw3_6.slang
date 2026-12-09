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
    float2 uv;
    float2 max_principal_uv;
    bool is_sphere;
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
    Texture2D<float4> hatching_texture_dark;
    SamplerState Kd_sampler;
    StructuredBuffer<float2> vertex_uvs;
    bool has_texture;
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
                  Texture2D<float4> hatching_texture_dark,
                  SamplerState Kd_sampler,
                  StructuredBuffer<float2> vertex_uvs,
                  uniform bool has_texture,
                  RWStructuredBuffer<float> bayersMatrix,
                  uniform int bayersSize) {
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
    scene.max_depth = 1;
    scene.min_principal_directions = min_principal_directions;
    scene.max_principal_directions = max_principal_directions;
    scene.Kd_texture = Kd_texture;
    scene.hatching_texture = hatching_texture;
    scene.hatching_texture_dark = hatching_texture_dark;
    scene.Kd_sampler = Kd_sampler;
    scene.vertex_uvs = vertex_uvs;
    scene.has_texture = has_texture;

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
                              out ray_intersect_output hit) {
    bool found_shape = false;
    hit.t_min = float.maxValue;
    hit.normal = float3(1);
    hit.shape_index = -1;
    hit.hit_pos = float3(0);
    hit.b = float3(0);
    hit.min_principal = float3(0);
    hit.max_principal = float3(0);
    hit.tri_vertices = uint3(0);
    hit.is_sphere = true;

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

            if (t_intersect < hit.t_min) {
                hit.t_min = t_intersect;
                hit.shape_index = i;
                float3 normal = normalize(o_t + hit.t_min * d_t - sphere.center);
                float3x3 world_to_obj_3x3 = float3x3(shape.world_to_obj);
                hit.normal = normalize(mul(transpose(world_to_obj_3x3), normal));
                found_shape = true;
                hit.hit_pos = xform_pt(shape.obj_to_world, o_t + hit.t_min * d_t);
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
                                                 o_t, d_t, EPSILON, hit.t_min);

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

                        if (!intersect_tri(p0, p1, p2, o_t, d_t, EPSILON, hit.t_min, b, t)) continue;
                        t_intersect = t;

                        if (t_intersect < hit.t_min) {
                            hit.t_min = t_intersect;
                            hit.shape_index = i;
                            hit.b = b;

                            // Compute the triangle normal, then transform it
                            // from object space to world space.
                            // We can get the normal vectors from the buffer given to us
                            float3 n0 = scene.vertex_normals[tri.x];
                            float3 n1 = scene.vertex_normals[tri.y];
                            float3 n2 = scene.vertex_normals[tri.z];

                            float3 normal = normalize(b[0] * n0 + b[1] * n1 + b[2] * n2);
                            float3x3 world_to_obj_3x3 = float3x3(shape.world_to_obj);
                            float3x3 obj_to_world_3x3 = float3x3(shape.obj_to_world);
                            hit.normal = normalize(mul(transpose(world_to_obj_3x3), normal));
                            found_shape = true;
                            hit.hit_pos = xform_pt(shape.obj_to_world, o_t + hit.t_min * d_t);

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
                            hit.min_principal = normalize(min_vector - dot(min_vector, hit.normal) * hit.normal);

                            float3 max_vector_obj = b[0] * x0 + b[1] * x1 + b[2] * x2;
                            float3 max_vector = mul(obj_to_world_3x3, max_vector_obj);
                            hit.max_principal = normalize(max_vector - dot(max_vector, hit.normal) * hit.normal);

                            hit.tri_vertices = tri;
                            hit.is_sphere = false;
                            
                            // we have everything we need to get the UV data, which is used
                            // on textured meshes to do texture sampling
                            if (scene.has_texture) {

                                float2 uv0 = scene.vertex_uvs[hit.tri_vertices[0]];
                                float2 uv1 = scene.vertex_uvs[hit.tri_vertices[1]];
                                float2 uv2 = scene.vertex_uvs[hit.tri_vertices[2]];
                                hit.uv = b[0] * uv0 + b[1] * uv1 + b[2] * uv2;

                                // to draw hatching lines, we want to convert the 
                                // 3D principal curvature directions into the uv space, which is 2D
                                
                                // we compute two vectors, T = derivative of position p with respect to u
                                // and B = derivative of p with respect to v

                                // for edges e1, e2,
                                // e1 = (uv1.x - uv0.x) * T + (uv1.y - uv0.y) * B
                                // e2 = (uv2.x - uv0.x) * T + (uv2.y - uv0.y) * B
                                // we already know e1, e2, uv1, and uv2, so T and B are the unknowns
                                // then we can use linear algebra to solve for T and B
                                // (we can make a 2x2 matrix and use the shortcut for inverting 2x2 matrices)


                                float3 e1 = p1 - p0;
                                float3 e2 = p2 - p0;
                                float2 duv1 = uv1 - uv0;
                                float2 duv2 = uv2 - uv0;
                                float det = duv1.x * duv2.y - duv2.x * duv1.y;

                                float2 dir_uv = float2(1.0, 0.0);
                                // the matrix gotta be invertible (determinant != 0)
                                if (abs(det) > 0.000001) {
                                    // the shortcut I mentioned
                                    float3 T = (duv2.y * e1 - duv1.y * e2) / det;
                                    float3 B = (-duv2.x * e1 + duv1.x * e2) / det;


                                    // this is important! we use object space instead of world space,
                                    // so that scaling the object doesn't mess with anything
                                    float3 max_obj = normalize(max_vector_obj - dot(max_vector_obj, normal) * normal);
                                    // now we can convert the principal curvature into the uv space coordinates:
                                    float2 proj = float2(dot(max_obj, T), dot(max_obj, B));
                                    dir_uv = normalize(proj);
                                    
                                }
                                hit.max_principal_uv = dir_uv; 
                                

                            }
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
    float2 uv = hit.uv;
    float3 Kd;
    if (scene.has_texture && !hit.is_sphere) Kd = scene.Kd_texture.Sample(scene.Kd_sampler, uv).rgb;
    else Kd = scene.shapes[hit.shape_index].Kd;
    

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

            // CONFIG: set to true to use cel shading
            bool use_cel_color = true;
            float3 light_color = normalize(light.intensity);

            if (use_cel_color) {
                color += get_cel_color(-d_light, v, light_color, hit.normal,
                                    Kd, float3(0.4), 64) / scene.num_lights;
            }
            else color += Kd * light_color * max(dot(hit.normal, -d_light), 0);
            
            
            is_in_shadow = false;
        }

        
        // if (scene.has_texture) color += Kd;
    }
    float3 ambient = Kd * 0.5;
    color += ambient;
    if (scene.has_texture) {
        // CONFIG: Uncomment this line if you just want to see the texture with no hatching
        return color;
        float lightness = dot(color, float3(1)) / 3;
        // CONFIG: comment this line out if you wanna see the texture colors in addition to the hatching
        // but this looks weird with the Dolphin render
        color = float3(1); 
        if (!hit.is_sphere && (lightness < 0.4 || is_in_shadow)) {
            // apply hatching for shadowy parts
            // we also use the lightness a little bit, so that more of the
            // color data can be represented
            color *= (sample_hatching_texture(hit, scene, lightness < 0.2) + float3(0.05) * lightness);
        }
    }

    // return abs(hit.min_principal); // <--- enable this for cool rainbowy effects
    return color;
}

float3 sample_hatching_texture(ray_intersect_output hit, scene_info scene, bool dark) {
    
    float2 scaled_uv = hit.uv * 5; // scale it by an arbitrary amount if the lines are too big/small

    float2 dir_u = hit.max_principal_uv; // along max curvature
    float2 dir_v = float2(-dir_u.y, dir_u.x); // perpendicular (90 deg)

    float2 tex_uv = float2(
        dot(scaled_uv, dir_u),
        dot(scaled_uv, dir_v)
    );

    if (dark) return scene.hatching_texture_dark.Sample(scene.Kd_sampler, tex_uv).rgb;
    else return scene.hatching_texture.Sample(scene.Kd_sampler, tex_uv).rgb;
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
    float depth_diff_threshold = 0.5; // lower value = more dark regions
    float curvature_threshold = 0.1; // higher value = more dark regions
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

}

// this one checks suggestive contours
bool check_curvature_buffer(RWStructuredBuffer<float> curvatureBuffer, float curvature_threshold, uint flat_position) {
    bool draw_outline = false;
    if (curvatureBuffer[flat_position] < curvature_threshold) draw_outline = true;
    return draw_outline;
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

float3 ditherPixel(float3 color, float threshold, int colorSpace){
    float3 c = color; 
    // float check = (color.r + color.g + color.b)/3.0; 
    if(color.r < threshold){ c.r = 0; }
    if(color.g < threshold){ c.g = 0; }
    if(color.b < threshold){ c.b = 0; }
    // float r = color.r + colorSpace*(threshold-0.5); 
    // float g = color.g + colorSpace*(threshold-0.5); 
    // float b = color.b + colorSpace*(threshold-0.5); 
    return c;
}

float3 ditherPixelRGB(float3 color, float threshold, int numColors){
    float3 c = color; 
    c.rgb += threshold*0.2; 
    c.rgb = floor(c.rgb * (numColors-1) + 0.5) / (numColors-1);
    return c;
}

float createThreshold(RWStructuredBuffer<float> bayersMatrix, int x, int y, int MatrixSize){
    uint idx = (x % MatrixSize)*MatrixSize + (y % MatrixSize);
    return bayersMatrix[idx];  
}

[shader("compute")]
[numthreads(8, 8, 1)]
void halftone(uint2 tid: SV_DispatchThreadID,
             RWStructuredBuffer<float> depth_buffer,
             RWStructuredBuffer<float> curvature_buffer,
             RWTexture2D<float4> image,
             RWStructuredBuffer<float> bayersMatrix,
             uniform int MatrixSize,
             uniform float time
             ) {
    uint width, height;
    image.GetDimensions(width, height);
    if (tid.x >= width || tid.y >= height) {
        return;
    }

    // Get Information of color, sizes and the position of the pixel in relation to the Bayers Matrix. 
    float3 color = image[tid].rgb; 
    float sizeSquared = MatrixSize*MatrixSize;
    // Get the depth of the pixel to have dithering only apply to non-background pixels.
    uint flat_position = tid.x * height + tid.y;
    float depth = depth_buffer[flat_position];

    float2 pixel_position = float2((tid.x + 0.5)/width, (tid.y + 0.5)/height); 
    int x = int(pixel_position.x * width) % MatrixSize;
    int y = int(pixel_position.y * height) % MatrixSize;
    float t = createThreshold(bayersMatrix, x, y, MatrixSize);
    if (depth != 0xffffffff) {
        // Get the current Index of the tid in relation to the Bayer Matrix.
        // uint idx = (tid.x % MatrixSize)*MatrixSize + (tid.y % MatrixSize);
        // image[tid] = ditherPixel(color,t,1);
        image[tid] = float4(ditherPixelRGB(color, t, animate_matrix_size(MatrixSize, time)), 1);
    }
    else image[tid] = float4(ditherPixel(animate_background_color(color, time),t,10), 1);
}

// for use with the mace scene, where we do a special "impact" animation
int animate_matrix_size(uniform int base_size, uniform float time) {
    float impact_time = 6.15;
    if (time < impact_time) return base_size;
    else {
        int subtract_from_size = int((1.1 - (pow(time - impact_time, 0.5))) * base_size);
        if (subtract_from_size < 0) return base_size;
        else return base_size - subtract_from_size;       
    }
}

// for use with the mace scene, where we do a special "impact" animation
float3 animate_background_color(uniform float3 color, uniform float time) {
    float impact_time = 6.15;
    if (time < impact_time) return color;
    else {
        float multiply_color = (pow(time - impact_time, 1.5));
        return color * multiply_color;
    }
}