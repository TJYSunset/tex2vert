use anyhow::{Result, anyhow, bail};
use clap::Parser;
use dashmap::{DashMap, DashSet};
use glam::{UVec2, Vec2, Vec3};
use image::imageops::flip_vertical_in_place;
use image::{ImageReader, Rgb, RgbImage};
use itertools::Itertools;
use mimalloc::MiMalloc;
use palette::{LinSrgb, Srgb};
use parry2d::math::Pose2;
use parry2d::query::details::intersection_test_cuboid_triangle;
use rayon::prelude::*;
use std::collections::HashMap;
use std::fs::File;
use std::io::BufWriter;
use std::io::Write;
use std::ops::{Add, Mul, Sub};
use tobj::LoadOptions;

#[global_allocator]
static GLOBAL: MiMalloc = MiMalloc;

type Slab<T> = Box<boxcar::Vec<T>>;

#[derive(Parser, Debug)]
#[command()]
struct Args {
    /// Path to input file
    input: String,

    /// Path to output file
    #[arg(short, long)]
    output: Option<String>,

    /// Number of edge segments after subdividing an edge (>=1)
    #[arg(short = 'd', long, default_value_t = 8)]
    subd: usize,

    /// Model scaling
    #[arg(short = 's', long, default_value_t = 1.0)]
    scale: f32,
}

impl Args {
    fn output(&self) -> String {
        self.output
            .clone()
            .unwrap_or_else(|| format!("{}.tex2vert.obj", &self.input))
    }
}

fn main() -> Result<()> {
    let args = Args::parse();
    if args.subd < 1 {
        bail!("Subdivision level must be at least 1");
    }
    let (obj, material) = tobj::load_obj(
        &args.input,
        &LoadOptions {
            triangulate: true,
            ignore_points: true,
            ignore_lines: true,
            ..Default::default()
        },
    )?;
    let materials = material?;

    let out = OutMesh {
        vertices: Box::new(Default::default()),
        faces: Box::new(Default::default()),
        colors: DashSet::new(),
        scale: args.scale,
    };

    for (i, model) in obj.iter().enumerate() {
        println!("{}/{} {}", i + 1, obj.len(), &model.name);
        let offset = out.vertices.count();
        if let Some(material_id) = model.mesh.material_id
            && let Some(material) = materials.get(material_id)
        {
            if let Some(texture_path) = material.diffuse_texture.as_ref() {
                let texture = Texture::new(ImageReader::open(texture_path)?.decode()?.to_rgb8());
                let mesh = Mesh::new(&model.mesh, &texture)?;
                for (pos, color) in mesh.positions.iter().zip_eq(mesh.colors.iter()) {
                    out.push_vert(*pos, *color);
                }
                mesh.tris
                    .par_iter()
                    .map(|tri| process_triangle(&mesh, &texture, offset, *tri, args.subd, &out))
                    .collect::<Result<()>>()?;
            } else {
                let color = Srgb::<u8>::from(LinSrgb::from(
                    material
                        .diffuse
                        .ok_or_else(|| anyhow!("Mesh {} is missing color", &model.name))?,
                ));
                for pos in model.mesh.positions.as_chunks::<3>().0 {
                    out.push_vert(Vec3::from(*pos), Rgb([color.red, color.green, color.blue]));
                }
                for tri in model.mesh.indices.as_chunks::<3>().0 {
                    out.push_tri(
                        tri[0] as usize + offset,
                        tri[1] as usize + offset,
                        tri[2] as usize + offset,
                    );
                }
            }
        }
    }

    let mut writer = BufWriter::new(File::create(args.output())?);

    for (pos, color) in out.vertices.into_iter() {
        writeln!(
            writer,
            "v {} {} {} {} {} {}",
            pos.x,
            pos.y,
            pos.z,
            color.0[0] as f32 / u8::MAX as f32,
            color.0[1] as f32 / u8::MAX as f32,
            color.0[2] as f32 / u8::MAX as f32
        )?;
    }

    for face in out.faces.into_iter() {
        writeln!(writer, "f {} {} {}", face[0] + 1, face[1] + 1, face[2] + 1)?;
    }

    println!();
    for (i, color) in out.colors.iter().enumerate() {
        println!(
            "color no. {}: #{:02x}{:02x}{:02x}",
            i, color.0[0], color.0[1], color.0[2]
        );
    }

    Ok(())
}

fn process_triangle(
    mesh: &Mesh,
    texture: &Texture,
    offset: usize,
    mut tri: OriginalTri,
    subd: usize,
    out: &OutMesh,
) -> Result<()> {
    let mut corner_indices = tri.pos_indices.map(|x| x + offset);
    let mut corner_positions = tri.corner_positions(mesh);
    let mut corner_uvs = tri.corner_uvs(mesh);
    let mut neighbors: [_; 3] = tri
        .neighbors(mesh)?
        .into_iter()
        .map(|(edge, neighbor)| -> Result<_> {
            Ok((edge, neighbor, neighbor.should_subd(mesh, texture, subd)?))
        })
        .collect::<Result<Vec<_>>>()?
        .try_into()
        .unwrap();
    let shift = match neighbors.map(|(_, _, x)| x) {
        [false, false, false] | [true, false, false] | [true, true, false] | [true, true, true] => {
            0
        }
        [false, true, false] | [false, true, true] => 2,
        [false, false, true] | [true, false, true] => 1,
    };
    shift_array(&mut tri.pos_indices, shift);
    shift_array(&mut tri.uv_indices, shift);
    shift_array(&mut corner_indices, shift);
    shift_array(&mut corner_positions, shift);
    shift_array(&mut corner_uvs, shift);
    shift_array(&mut neighbors, shift);
    let subd_verts = tri.subd_verts(mesh, texture, subd);
    let tris = tri.subd_tris(&subd_verts, subd);
    let should_subd =
        neighbors.iter().all(|(_, _, div)| *div) || tri.should_subd(mesh, texture, subd)?;
    let edge_verts = neighbors.map(|(edge, _, neighbor_subd)| {
        if should_subd || neighbor_subd {
            let canonical_edge = OriginalEdge(edge.0.min(edge.1), edge.0.max(edge.1));
            let mut verts = mesh
                .new_edge_verts
                .entry(canonical_edge)
                .or_insert_with(|| canonical_edge.subd(mesh, texture, tri, subd, out))
                .to_owned();
            if edge.0 > edge.1 {
                verts.reverse();
            }
            Some(verts)
        } else {
            None
        }
    });
    let indices = (0..=subd)
        .map(|i| {
            (0..=i)
                .map(|j| {
                    if i == 0 && j == 0 {
                        Some(corner_indices[0])
                    } else if i == subd && j == 0 {
                        Some(corner_indices[1])
                    } else if i == subd && j == subd {
                        Some(corner_indices[2])
                    } else if j == 0 {
                        if let Some(edge) = &edge_verts[0] {
                            Some(edge[i - 1])
                        } else {
                            None
                        }
                    } else if i == subd {
                        if let Some(edge) = &edge_verts[1] {
                            Some(edge[j - 1])
                        } else {
                            None
                        }
                    } else if j == i {
                        if let Some(edge) = &edge_verts[2] {
                            Some(edge[subd - i - 1])
                        } else {
                            None
                        }
                    } else {
                        Some(out.push_vert(subd_verts[i][j].pos, subd_verts[i][j].color))
                    }
                })
                .collect_vec()
        })
        .collect_vec();
    if should_subd {
        for tri in tris.iter() {
            out.push_tri(
                indices[tri.a.coords.0][tri.a.coords.1].unwrap(),
                indices[tri.b.coords.0][tri.b.coords.1].unwrap(),
                indices[tri.c.coords.0][tri.c.coords.1].unwrap(),
            );
        }
    } else {
        match neighbors.map(|(_, _, div)| div) {
            [false, false, false] => {
                out.push_tri(corner_indices[0], corner_indices[1], corner_indices[2]);
            }
            [true, false, false] => {
                for i in 1..=subd {
                    out.push_tri(
                        indices[i - 1][0].unwrap(),
                        indices[i][0].unwrap(),
                        indices[subd][subd].unwrap(),
                    );
                }
            }
            [true, true, false] => {
                out.push_tri(
                    indices[subd - 1][0].unwrap(),
                    indices[subd][0].unwrap(),
                    indices[subd][1].unwrap(),
                );
                for i in 0..(subd - 1) {
                    out.push_quad(
                        indices[i][0].unwrap(),
                        indices[i + 1][0].unwrap(),
                        indices[subd][subd - i - 1].unwrap(),
                        indices[subd][subd - i].unwrap(),
                    );
                }
            }
            _ => unreachable!(),
        }
    }

    Ok(())
}

const BLOCK_COUNT: usize = 32;

struct Texture {
    image: RgbImage,
    block_colors: [[Option<Rgb<u8>>; BLOCK_COUNT]; BLOCK_COUNT],
}

impl Texture {
    fn new(mut image: RgbImage) -> Self {
        flip_vertical_in_place(&mut image);
        let size = Vec2::new(image.dimensions().0 as f32, image.dimensions().1 as f32);
        let block_size = size / BLOCK_COUNT as f32;

        let block_colors = (0..BLOCK_COUNT)
            .into_par_iter()
            .map(|j| {
                (0..BLOCK_COUNT)
                    .into_par_iter()
                    .map(|i| {
                        let uv_min = block_size * Vec2::new(i as f32, j as f32);
                        let uv_max = uv_min + block_size;
                        let uv_min = uv_min.map(|x| x.floor()).as_uvec2().max(UVec2::new(0, 0));
                        let uv_max = uv_max.map(|x| x.ceil()).as_uvec2().min(UVec2::new(
                            image.dimensions().0 - 1,
                            image.dimensions().1 - 1,
                        ));
                        (uv_min.y..=uv_max.y)
                            .cartesian_product(uv_min.x..=uv_max.x)
                            .map(|(x, y)| *image.get_pixel(x, y))
                            .all_equal_value()
                            .ok()
                    })
                    .collect::<Vec<_>>()
                    .try_into()
                    .unwrap()
            })
            .collect::<Vec<_>>()
            .try_into()
            .unwrap();
        Self {
            image,
            block_colors,
        }
    }

    fn single_color(&self, uvs: &[Vec2; 3]) -> Option<Rgb<u8>> {
        let min = (uvs[0].min(uvs[1]).min(uvs[2]) * BLOCK_COUNT as f32)
            .map(|x| x.floor())
            .as_uvec2()
            .max(UVec2::new(0, 0));
        let max = (uvs[0].max(uvs[1]).max(uvs[2]) * BLOCK_COUNT as f32)
            .map(|x| x.ceil())
            .as_uvec2()
            .min(UVec2::new(BLOCK_COUNT as u32 - 1, BLOCK_COUNT as u32 - 1));
        (min.x..=max.x)
            .cartesian_product(min.y..=max.y)
            .filter_map(|(i, j)| {
                let local =
                    uvs.map(|x| x - (Vec2::new(i as f32, j as f32) + 0.5) / BLOCK_COUNT as f32);
                let tri = parry2d::shape::Triangle::new(local[0], local[1], local[2]);
                let cell = parry2d::shape::Cuboid::new(Vec2::new(
                    0.5 / BLOCK_COUNT as f32,
                    0.5 / BLOCK_COUNT as f32,
                ));
                if intersection_test_cuboid_triangle(&Pose2::identity(), &cell, &tri) {
                    Some(self.block_colors[i as usize][j as usize])
                } else {
                    None
                }
            })
            .all_equal_value()
            .ok()
            .flatten()
    }

    fn sample(&self, uv: Vec2) -> Rgb<u8> {
        let (width, height) = self.image.dimensions();
        *self.image.get_pixel(
            ((uv.x * width as f32).round() as u32).clamp(0, width - 1),
            ((uv.y * height as f32).round() as u32).clamp(0, height - 1),
        )
    }
}

struct OutMesh {
    vertices: Slab<(Vec3, Rgb<u8>)>,
    faces: Slab<[usize; 3]>,
    colors: DashSet<Rgb<u8>>,
    scale: f32,
}

impl OutMesh {
    fn push_vert(&self, pos: Vec3, color: Rgb<u8>) -> usize {
        self.colors.insert(color);
        self.vertices.push((pos * self.scale, color))
    }

    fn push_tri(&self, a: usize, b: usize, c: usize) {
        self.faces.push([a, b, c]);
    }

    fn push_quad(&self, a: usize, b: usize, c: usize, d: usize) {
        self.faces.push([a, b, c]);
        self.faces.push([a, c, d]);
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct SubdCoords(usize, usize);

impl SubdCoords {
    fn interpolate<T: Copy + Add<Output = T> + Sub<Output = T> + Mul<f32, Output = T>>(
        &self,
        a: T,
        b: T,
        c: T,
        subd: usize,
    ) -> T {
        a + (b - a) * (self.0 as f32 / subd as f32) + (c - b) * (self.1 as f32 / subd as f32)
    }
}

#[derive(Clone, Copy, Debug)]
struct SubdVert {
    coords: SubdCoords,
    pos: Vec3,
    color: Rgb<u8>,
}

#[derive(Clone, Copy, Debug)]
struct SubdTri {
    a: SubdVert,
    b: SubdVert,
    c: SubdVert,
}

struct Mesh {
    positions: Vec<Vec3>,
    texcoords: Vec<Vec2>,
    colors: Vec<Rgb<u8>>,
    tris: Vec<OriginalTri>,
    edge_users: HashMap<OriginalEdge, Vec<OriginalTri>>,
    new_edge_verts: DashMap<OriginalEdge, Vec<usize>>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
struct OriginalEdge(usize, usize);

#[derive(Clone, Copy, Debug)]
struct OriginalTri {
    pos_indices: [usize; 3],
    uv_indices: [usize; 3],
}

impl PartialEq for OriginalTri {
    fn eq(&self, other: &Self) -> bool {
        other
            .pos_indices
            .iter()
            .sorted()
            .zip(self.pos_indices.iter().sorted())
            .all(|(a, b)| a == b)
    }
}

impl Mesh {
    fn new(mesh: &tobj::Mesh, texture: &Texture) -> Result<Self> {
        if !mesh.face_arities.is_empty() {
            bail!("Mesh is not triangulated");
        }
        let positions = mesh
            .positions
            .as_chunks::<3>()
            .0
            .into_iter()
            .map(|x| Vec3::from(*x))
            .collect_vec();
        let texcoords = mesh
            .texcoords
            .as_chunks::<2>()
            .0
            .into_iter()
            .map(|x| Vec2::from(*x))
            .collect_vec();
        let tris = mesh
            .indices
            .as_chunks::<3>()
            .0
            .into_iter()
            .zip_eq(mesh.texcoord_indices.as_chunks::<3>().0.into_iter())
            .map(|(pos_indices, uv_indices)| OriginalTri {
                pos_indices: pos_indices.map(|x| x as usize),
                uv_indices: uv_indices.map(|x| x as usize),
            })
            .collect_vec();

        let mut colors = vec![Rgb([0, 0, 0]); positions.len()];
        for tri in tris.iter() {
            for (&idx, &uv_idx) in tri.pos_indices.iter().zip(tri.uv_indices.iter()) {
                let uv = texcoords[uv_idx];
                colors[idx] = texture.sample(uv);
            }
        }
        let mut edge_users = HashMap::new();
        for tri in tris.iter() {
            edge_users
                .entry(OriginalEdge(tri.pos_indices[0], tri.pos_indices[1]))
                .or_insert_with(Vec::new)
                .push(*tri);
            edge_users
                .entry(OriginalEdge(tri.pos_indices[1], tri.pos_indices[0]))
                .or_insert_with(Vec::new)
                .push(*tri);
            edge_users
                .entry(OriginalEdge(tri.pos_indices[1], tri.pos_indices[2]))
                .or_insert_with(Vec::new)
                .push(*tri);
            edge_users
                .entry(OriginalEdge(tri.pos_indices[2], tri.pos_indices[1]))
                .or_insert_with(Vec::new)
                .push(*tri);
            edge_users
                .entry(OriginalEdge(tri.pos_indices[2], tri.pos_indices[0]))
                .or_insert_with(Vec::new)
                .push(*tri);
            edge_users
                .entry(OriginalEdge(tri.pos_indices[0], tri.pos_indices[2]))
                .or_insert_with(Vec::new)
                .push(*tri);
        }

        Ok(Self {
            positions,
            texcoords,
            colors,
            tris,
            edge_users,
            new_edge_verts: DashMap::new(),
        })
    }
}

impl OriginalEdge {
    fn subd(
        &self,
        mesh: &Mesh,
        texture: &Texture,
        tri: OriginalTri,
        subd: usize,
        out: &OutMesh,
    ) -> Vec<usize> {
        let pos0 = mesh.positions[self.0];
        let pos1 = mesh.positions[self.1];
        let uv0 = mesh.texcoords
            [tri.uv_indices[tri.pos_indices.iter().position(|x| *x == self.0).unwrap()]];
        let uv1 = mesh.texcoords
            [tri.uv_indices[tri.pos_indices.iter().position(|x| *x == self.1).unwrap()]];
        (1..subd)
            .into_iter()
            .map(|x| {
                let pos = pos0.lerp(pos1, x as f32 / subd as f32);
                let uv = uv0.lerp(uv1, x as f32 / subd as f32);
                let color = texture.sample(uv);
                out.push_vert(pos, color)
            })
            .collect_vec()
    }
}

impl OriginalTri {
    fn edge_uv(&self, edge: OriginalEdge) -> [usize; 2] {
        [edge.0, edge.1]
            .map(|x| self.uv_indices[self.pos_indices.iter().position(|y| x == *y).unwrap()])
    }
    fn corner_positions(&self, mesh: &Mesh) -> [Vec3; 3] {
        self.pos_indices.map(|x| mesh.positions[x])
    }
    fn corner_uvs(&self, mesh: &Mesh) -> [Vec2; 3] {
        self.uv_indices.map(|x| mesh.texcoords[x])
    }
    fn neighbors(&self, mesh: &Mesh) -> Result<[(OriginalEdge, OriginalTri); 3]> {
        Ok([
            OriginalEdge(self.pos_indices[0], self.pos_indices[1]),
            OriginalEdge(self.pos_indices[1], self.pos_indices[2]),
            OriginalEdge(self.pos_indices[2], self.pos_indices[0]),
        ]
        .into_iter()
        .map(|edge| {
            mesh.edge_users[&edge]
                .iter()
                .filter(|x| *x != self)
                .exactly_one()
                .map(|x| (edge, *x))
                .map_err(|_| anyhow!("Non manifold mesh"))
        })
        .collect::<Result<Vec<_>>>()?
        .try_into()
        .unwrap())
    }
    fn subd_verts(&self, mesh: &Mesh, texture: &Texture, subd: usize) -> Vec<Vec<SubdVert>> {
        let corner_positions = self.corner_positions(mesh);
        let corner_uvs = self.corner_uvs(mesh);
        (0..=subd)
            .map(|i| {
                (0..=i)
                    .map(|j| {
                        let coords = SubdCoords(i, j);
                        let pos = coords.interpolate(
                            corner_positions[0],
                            corner_positions[1],
                            corner_positions[2],
                            subd,
                        );
                        let uv =
                            coords.interpolate(corner_uvs[0], corner_uvs[1], corner_uvs[2], subd);
                        let color = texture.sample(uv);
                        SubdVert { coords, pos, color }
                    })
                    .collect_vec()
            })
            .collect_vec()
    }
    fn subd_tris(&self, subd_verts: &Vec<Vec<SubdVert>>, subd: usize) -> Vec<SubdTri> {
        (0..subd)
            .flat_map(|i| {
                let subd_verts = &subd_verts;
                (0..=i)
                    .map(move |j| {
                        let a = subd_verts[i][j];
                        let b = subd_verts[i + 1][j];
                        let c = subd_verts[i + 1][j + 1];
                        SubdTri { a, b, c }
                    })
                    .chain((0..i).map(move |j| {
                        let a = subd_verts[i][j];
                        let b = subd_verts[i + 1][j + 1];
                        let c = subd_verts[i][j + 1];
                        SubdTri { a, b, c }
                    }))
            })
            .collect_vec()
    }
    fn should_subd(&self, mesh: &Mesh, texture: &Texture, subd: usize) -> Result<bool> {
        let corner_uvs = self.corner_uvs(mesh);
        if self
            .neighbors(mesh)?
            .iter()
            .any(|(edge, neighbor)| self.edge_uv(*edge) != neighbor.edge_uv(*edge))
        {
            Ok(true)
        } else if texture.single_color(&corner_uvs).is_some() {
            Ok(false)
        } else {
            let subd_verts = self.subd_verts(mesh, texture, subd);
            Ok(subd_verts
                .iter()
                .flatten()
                .map(|x| x.color)
                .all_equal_value()
                .is_err())
        }
    }
}

/// 0 -> 0, 1, 2
/// 1 -> 2, 0, 1
/// 2 -> 1, 2, 0
fn shift_array<T: Copy>(array: &mut [T; 3], n: usize) {
    match n % 3 {
        0 => {}
        1 => {
            let x = array[2];
            array[2] = array[1];
            array[1] = array[0];
            array[0] = x;
        }
        2 => {
            let x = array[0];
            array[0] = array[1];
            array[1] = array[2];
            array[2] = x;
        }
        _ => unreachable!(),
    }
}
