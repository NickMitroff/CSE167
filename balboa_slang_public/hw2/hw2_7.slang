StructuredBuffer<float3> vertices;
StructuredBuffer<float3> vertex_normals;
StructuredBuffer<float2> vertex_uvs;
uniform float4x4 MVP;
uniform float4x4 model_matrix;
uniform float3x3 normal_matrix; // inverse transpose of the top-left 3x3 above
uniform float3 light_dir;
uniform float3 light_color;
uniform float3 camera_position;
uniform float3 Ks;
uniform float exponent;
Texture2D<float4> Kd_texture;
SamplerState Kd_sampler;

struct VertexOutput {
    float4 position : SV_Position;
    float3 world_position : TEXCOORD0;
    float3 world_normal : TEXCOORD1;
    float2 uv : TEXCOORD2;
};

[shader("vertex")]
VertexOutput vertex_main(uint vid: SV_VertexID) {
    VertexOutput output;
    // HW 2.6: your code here
    float4 vertex = float4(vertices[vid], 1.0);
    float4 vertex_world = mul(model_matrix, vertex);
    vertex = mul(MVP, vertex);
    output.position = vertex;
    output.world_position = float3(vertex_world.x, vertex_world.y, vertex_world.z);
    output.world_normal = vertex_normals[vid];
    output.uv = vertex_uvs[vid];
    return output;
}

[shader("fragment")]
float4 fragment_main(VertexOutput input) : SV_Target {
    // HW 2.6: your code here
    // float4 p_raw = mul(MVP, float4(input.world_position, 1));
    // float3 p = float3(p_raw.x, p_raw.y, p_raw.z);
    // float3 p = float3(input.position.x, input.position.y, input.position.z);
    float3 p = input.world_position;
    float3 l = light_dir;
    float3 v = normalize(camera_position - p);
    float3 E = light_color;

    // get surface normal
    float3x3 N = normal_matrix;
    float3 n = mul(N, normalize(input.world_normal));
    float3 C = get_cel_color(l, v, E, n, input);
    // float3 C = get_photoreal_color(l, v, E, n, input);
    return float4(C, 1.0);
}

float3 get_cel_color(float3 l, float3 v, float3 E, float3 n, VertexOutput input) {
    

    // constants
    float ambient_amount = 0.4;
    float diffuse_threshold = 0;
    float rim_threshold = 0.7;
    float rim_exponent = 0.1;
    float specular_threshold = 0.99;


    // ambient
    float3 Kd = Kd_texture.Sample(Kd_sampler, input.uv).rgb;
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

float3 get_photoreal_color(float3 l, float3 v, float3 E, float3 n, VertexOutput input) {
    
    // ambient
    float3 Kd = Kd_texture.Sample(Kd_sampler, input.uv).rgb;
    float3 Ca = 0.2 * Kd;

    // diffuse
    float3 Cd = (Kd * E) * (max(0, dot(n, l)));

    // specular
    float3 r = reflect(-l, n);
    float3 Cs = float3(0);
    if (dot(n, l) > 0) Cs = (Ks * E) * pow(max(0, dot(r, v)), exponent);
    float3 C = Ca + Cd + Cs;
    return C;
}