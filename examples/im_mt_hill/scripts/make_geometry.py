#!/usr/bin/env python3
"""
Write the Gmsh geometries of the hill inversion case (built-in kernel,
explicit entities).

    geometry/mesh_inv.geo   inversion mesh: the earth inside the core box
                            (|x|, |y| <= P, z >= -C, hill included) is the
                            Core volume; the rest of the earth is Earth
    geometry/mesh_true.geo  true model of the block stage: hill and a
                            conductive block below it

Hill of Nam et al. (2007): 450 m high, 450 x 450 m top, 2000 x 2000 m base,
centered at the origin. Frame: X east, Y north, Z up, meters; the flat ground
is z = 0. Domain [-L, L]^2 x [-D, H]. The ground is split at |x|, |y| = P in
both meshes.

Physical volumes:
    mesh_inv.geo   1 Air, 2 Earth, 3 Core
    mesh_true.geo  1 Air, 2 Earth, 3 Block

Usage (from the repository root):
    python3 examples/im_mt_hill/scripts/make_geometry.py
"""
import argparse
import os

CASE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")

HILL_BASE, HILL_TOP, HILL_HEIGHT = 1000.0, 225.0, 450.0
BLOCK = ((-500.0, 500.0), (-500.0, 500.0), (-1000.0, -500.0))


class Geo:
    """Points, lines and plane surfaces of a .geo file, shared by coordinates."""

    def __init__(self):
        self.points, self.lines, self.text = {}, {}, []
        self.num_loops = self.num_surfaces = 0

    def point(self, p):
        key = tuple(round(v, 3) for v in p)
        if key not in self.points:
            self.points[key] = len(self.points) + 1
            self.text.append(f"Point({self.points[key]}) = {{{key[0]:.1f}, {key[1]:.1f}, {key[2]:.1f}}};")
        return self.points[key]

    def line(self, a, b):
        key = (min(a, b), max(a, b))
        if key not in self.lines:
            self.lines[key] = len(self.lines) + 1
            self.text.append(f"Line({self.lines[key]}) = {{{key[0]}, {key[1]}}};")
        return self.lines[key] if a < b else -self.lines[key]

    def loop(self, corners):
        ids = [self.point(c) for c in corners]
        self.num_loops += 1
        edges = [self.line(ids[i], ids[(i + 1) % len(ids)]) for i in range(len(ids))]
        self.text.append(f"Curve Loop({self.num_loops}) = {{{', '.join(str(e) for e in edges)}}};")
        return self.num_loops

    def surface(self, *polygons):
        """Plane surface bounded by the first polygon, with the others as holes."""
        loops = [self.loop(p) for p in polygons]
        self.num_surfaces += 1
        self.text.append(f"Plane Surface({self.num_surfaces}) = {{{', '.join(str(v) for v in loops)}}};")
        return self.num_surfaces


def square(h, z):
    return [(-h, -h, z), (h, -h, z), (h, h, z), (-h, h, z)]


def box_faces(g, x, y, z):
    (x0, x1), (y0, y1), (z0, z1) = x, y, z
    return [g.surface([(x0, y0, z0), (x0, y1, z0), (x0, y1, z1), (x0, y0, z1)]),
            g.surface([(x1, y0, z0), (x1, y1, z0), (x1, y1, z1), (x1, y0, z1)]),
            g.surface([(x0, y0, z0), (x1, y0, z0), (x1, y0, z1), (x0, y0, z1)]),
            g.surface([(x0, y1, z0), (x1, y1, z0), (x1, y1, z1), (x0, y1, z1)]),
            g.surface(square_xy(x, y, z0)),
            g.surface(square_xy(x, y, z1))]


def square_xy(x, y, z):
    return [(x[0], y[0], z), (x[1], y[0], z), (x[1], y[1], z), (x[0], y[1], z)]


def side_faces(g, h, z0, z1):
    """The four vertical faces of the square column |x|, |y| <= h, z0 <= z <= z1."""
    c = square(h, 0.0)
    return [g.surface([(c[i][0], c[i][1], z0), (c[(i + 1) % 4][0], c[(i + 1) % 4][1], z0),
                       (c[(i + 1) % 4][0], c[(i + 1) % 4][1], z1), (c[i][0], c[i][1], z1)]) for i in range(4)]


def write_geo(path, title, true_model, a):
    g = Geo()
    L, D, H, P, C = a.L, a.D, a.H, a.P, a.C

    base, top = square(HILL_BASE, 0.0), square(HILL_TOP, HILL_HEIGHT)
    hill = [g.surface(top)] + [g.surface([base[i], base[(i + 1) % 4], top[(i + 1) % 4], top[i]]) for i in range(4)]
    ground_inner = g.surface(square(P, 0.0), base)
    ground_outer = g.surface(square(L, 0.0), square(P, 0.0))
    air = [g.surface(square(L, H))] + side_faces(g, L, 0.0, H)
    earth = [g.surface(square(L, -D))] + side_faces(g, L, -D, 0.0)

    shells = {"Air": [air + [ground_outer, ground_inner] + hill]}
    if true_model:
        block = box_faces(g, *BLOCK)
        shells["Earth"] = [earth + [ground_outer, ground_inner] + hill, block]
        shells["Block"] = [block]
        names = ["Air", "Earth", "Block"]
    else:
        core = side_faces(g, P, -C, 0.0) + [g.surface(square(P, -C))]
        shells["Earth"] = [earth + [ground_outer] + core]
        shells["Core"] = [core + [ground_inner] + hill]
        names = ["Air", "Earth", "Core"]

    out = [f"/*{'*' * 69}", "*", f"* {title}", "*",
           "* Written by examples/im_mt_hill/scripts/make_geometry.py.",
           "* Frame: X east, Y north, Z up (m); flat ground at z = 0.", "*",
           f"{'*' * 69}*/",
           f'DefineConstant[ hsurf = {{{a.hsurf:.1f}, Name "hsurf"}} ];',
           f'DefineConstant[ hcore = {{{a.hcore:.1f}, Name "hcore"}} ];',
           f'DefineConstant[ hpad = {{{a.hpad:.1f}, Name "hpad"}} ];',
           f'DefineConstant[ hmax = {{{a.hmax:.1f}, Name "hmax"}} ];', ""]
    out += g.text
    num_loops = 0
    for tag, name in enumerate(names, start=1):
        loops = []
        for faces in shells[name]:
            num_loops += 1
            out.append(f"Surface Loop({num_loops}) = {{{', '.join(str(f) for f in faces)}}};")
            loops.append(num_loops)
        out.append(f"Volume({tag}) = {{{', '.join(str(v) for v in loops)}}};")
        out.append(f'Physical Volume("{name}", {tag}) = {{{tag}}};')

    surfaces = ", ".join(str(s) for s in [ground_inner] + hill)
    out += ["",
            "// Ground and hill inside the core box, core region and padding",
            "Field[1] = Distance;", f"Field[1].SurfacesList = {{{surfaces}}};", "Field[1].Sampling = 120;",
            "Field[2] = Threshold;", "Field[2].InField = 1;",
            "Field[2].SizeMin = hsurf;", "Field[2].SizeMax = hcore;",
            "Field[2].DistMin = 100;", "Field[2].DistMax = 1000;", "Field[2].StopAtDistMax = 1;",
            "Field[3] = Box;", "Field[3].VIn = hcore;", "Field[3].VOut = hmax;",
            f"Field[3].XMin = {-P:.0f}; Field[3].XMax = {P:.0f};",
            f"Field[3].YMin = {-P:.0f}; Field[3].YMax = {P:.0f};",
            f"Field[3].ZMin = {-C:.0f}; Field[3].ZMax = {HILL_HEIGHT + 500:.0f};",
            "Field[3].Thickness = 3000;",
            "Field[4] = Box;", "Field[4].VIn = hpad;", "Field[4].VOut = hmax;",
            "Field[4].XMin = -10000; Field[4].XMax = 10000;",
            "Field[4].YMin = -10000; Field[4].YMax = 10000;",
            "Field[4].ZMin = -10000; Field[4].ZMax = 5000;",
            "Field[4].Thickness = 10000;"]
    fields = [2, 3, 4]
    if true_model:
        (x0, x1), (y0, y1), (z0, z1) = BLOCK
        out += ["Field[5] = Box;", "Field[5].VIn = hsurf;", "Field[5].VOut = hmax;",
                f"Field[5].XMin = {x0 - 200:.0f}; Field[5].XMax = {x1 + 200:.0f};",
                f"Field[5].YMin = {y0 - 200:.0f}; Field[5].YMax = {y1 + 200:.0f};",
                f"Field[5].ZMin = {z0 - 200:.0f}; Field[5].ZMax = {z1 + 200:.0f};",
                "Field[5].Thickness = 500;"]
        fields.append(5)
    out += ["Field[9] = Min;", f"Field[9].FieldsList = {{{', '.join(str(f) for f in fields)}}};",
            "Background Field = 9;", "",
            "Mesh.MeshSizeExtendFromBoundary = 0;",
            "Mesh.MeshSizeFromPoints = 0;",
            "Mesh.MeshSizeFromCurvature = 0;",
            "Mesh.MshFileVersion = 2.2;", ""]
    with open(path, "w") as f:
        f.write("\n".join(out))
    print(f"wrote {path}: {len(g.points)} points, {g.num_surfaces} surfaces, {len(names)} volumes")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("-L", type=float, default=25e3, help="Half-width of the domain (m). Default 25 km.")
    parser.add_argument("-D", type=float, default=25e3, help="Depth of the bottom (m). Default 25 km.")
    parser.add_argument("-H", type=float, default=25e3, help="Height of the top (m). Default 25 km.")
    parser.add_argument("-P", type=float, default=3e3, help="Half-width of the core box (m). Default 3 km.")
    parser.add_argument("-C", type=float, default=3e3, help="Depth of the core box (m). Default 3 km.")
    parser.add_argument("-hmax", type=float, default=6e3, help="Element size far from the survey (m).")
    args = parser.parse_args()
    geometry = os.path.join(CASE_DIR, "geometry")
    os.makedirs(geometry, exist_ok=True)
    for name, title, true_model, sizes in (
            ("mesh_inv.geo", "Hill inversion mesh (im_mt_hill)", False, (150.0, 400.0, 1500.0)),
            ("mesh_true.geo", "Hill and block, true model (im_mt_hill)", True, (120.0, 300.0, 1250.0))):
        args.hsurf, args.hcore, args.hpad = sizes
        write_geo(os.path.join(geometry, name), title, true_model, args)


if __name__ == "__main__":
    main()
