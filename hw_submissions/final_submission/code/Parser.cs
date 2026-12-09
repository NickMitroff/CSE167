using System;
using System.IO;
using System.Text;
using Unity.VisualScripting;
using UnityEngine;


public class Parser : MonoBehaviour
{
    [SerializeField] private Mesh mesh;
    [SerializeField] private string writePath;



    void Start()
    {

    }

    [ContextMenu("Parse")]
    public void Parse()
    {
        int numVertices = mesh.vertices.Length;
        int numFaces = mesh.triangles.Length / 3;

        Model model = new();

        // vertices
        model.vertices = mesh.vertices;

        // faces
        model.faces = new Vector3Int[numFaces];
        for (int i = 0; i < numFaces; i++)
        {
            int triIndex = i * 3;
            Vector3Int face = new Vector3Int(
                mesh.triangles[triIndex],
                mesh.triangles[triIndex + 1],
                mesh.triangles[triIndex + 2]);
            model.faces[i] = face;
        }

        // vertex colors
        model.vertex_colors = new Vector3[numVertices];
        Array.Fill<Vector3>(model.vertex_colors, Vector3.one);

        // vertex normals
        model.vertex_normals = mesh.normals;

        // vertex uvs
        Vector2[] rawUV = mesh.uv;
        model.vertex_uvs = new Vector2[rawUV.Length];
        for (int i = 0; i < rawUV.Length; i++)
        {
            model.vertex_uvs[i] = new Vector2(rawUV[i].x, 1.0f - rawUV[i].y);
        }

        string path = Path.GetFullPath(writePath);
        string json = JsonUtility.ToJson(model, true);
        json = json.Replace("\"x\":", "");
        json = json.Replace("\"y\":", "");
        json = json.Replace("\"z\":", "");
        json = json.Replace('{', '[');
        json = json.Replace('}', ']');
        char[] chars = json.ToCharArray();
        chars[0] = '{';
        chars[chars.Length - 1] = '}';
        FileStream fs = File.Create(path);
        byte[] bytes = new UTF8Encoding(true).GetBytes(chars);
        fs.Write(bytes, 0, bytes.Length);
        Debug.Log($"Wrote {bytes.Length} bytes to {path}");
        fs.Close();
    }

    public ModelConverted ConvertModel(Model model)
    {
        ModelConverted mc = new();
        mc.vertices = new VectorListData(model.vertices);
        mc.faces = new VectorIntListData(model.faces);
        mc.vertex_colors = new VectorListData(model.vertices);
        mc.vertex_normals = new VectorListData(model.vertices);
        mc.vertex_uvs = new VectorListData(model.vertices);
        return mc;
    }
}
