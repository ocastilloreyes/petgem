/*********************************************************************
*
* Layered MT test for im.mt
*
* Box [-1000,1000] x [-1000,1000] x [-9600,2000] m: layer 2 below
* z = -600, layer 1 in [-600, 0] and air above z = 0. make_case.py
* retags the cells by centroid (layer 1, layer 2, air, block).
*
*********************************************************************/
L  = 1000.0;   // half-width (m)
zb = -9600.0;  // bottom (m)
zi = -600.0;   // layer 1 / layer 2 interface (m)
zt = 2000.0;   // top (m)

X0 = -L; X1 = L;
Y0 = -L; Y1 = L;

// #################################################################
// #          Corner points of the four levels zb, zi, 0, zt       #
// #################################################################
Point(1)  = {X0, Y0, zb}; Point(2)  = {X1, Y0, zb}; Point(3)  = {X1, Y1, zb}; Point(4)  = {X0, Y1, zb};
Point(5)  = {X0, Y0, zi}; Point(6)  = {X1, Y0, zi}; Point(7)  = {X1, Y1, zi}; Point(8)  = {X0, Y1, zi};
Point(9)  = {X0, Y0, 0.0}; Point(10) = {X1, Y0, 0.0}; Point(11) = {X1, Y1, 0.0}; Point(12) = {X0, Y1, 0.0};
Point(13) = {X0, Y0, zt}; Point(14) = {X1, Y0, zt}; Point(15) = {X1, Y1, zt}; Point(16) = {X0, Y1, zt};

// #################################################################
// #                    Horizontal edges and faces                 #
// #################################################################
Line(1)  = {1, 2};   Line(2)  = {2, 3};   Line(3)  = {3, 4};   Line(4)  = {4, 1};
Line(5)  = {5, 6};   Line(6)  = {6, 7};   Line(7)  = {7, 8};   Line(8)  = {8, 5};
Line(9)  = {9, 10};  Line(10) = {10, 11}; Line(11) = {11, 12}; Line(12) = {12, 9};
Line(13) = {13, 14}; Line(14) = {14, 15}; Line(15) = {15, 16}; Line(16) = {16, 13};
Curve Loop(1) = {1, 2, 3, 4};     Plane Surface(1) = {1};
Curve Loop(2) = {5, 6, 7, 8};     Plane Surface(2) = {2};
Curve Loop(3) = {9, 10, 11, 12};  Plane Surface(3) = {3};
Curve Loop(4) = {13, 14, 15, 16}; Plane Surface(4) = {4};

// #################################################################
// #                    Vertical edges and side faces              #
// #################################################################
Line(17) = {1, 5};   Line(18) = {2, 6};   Line(19) = {3, 7};   Line(20) = {4, 8};
Line(21) = {5, 9};   Line(22) = {6, 10};  Line(23) = {7, 11};  Line(24) = {8, 12};
Line(25) = {9, 13};  Line(26) = {10, 14}; Line(27) = {11, 15}; Line(28) = {12, 16};

Curve Loop(5)  = {1, 18, -5, -17};   Plane Surface(5)  = {5};
Curve Loop(6)  = {2, 19, -6, -18};   Plane Surface(6)  = {6};
Curve Loop(7)  = {3, 20, -7, -19};   Plane Surface(7)  = {7};
Curve Loop(8)  = {4, 17, -8, -20};   Plane Surface(8)  = {8};
Curve Loop(9)  = {5, 22, -9, -21};   Plane Surface(9)  = {9};
Curve Loop(10) = {6, 23, -10, -22};  Plane Surface(10) = {10};
Curve Loop(11) = {7, 24, -11, -23};  Plane Surface(11) = {11};
Curve Loop(12) = {8, 21, -12, -24};  Plane Surface(12) = {12};
Curve Loop(13) = {9, 26, -13, -25};  Plane Surface(13) = {13};
Curve Loop(14) = {10, 27, -14, -26}; Plane Surface(14) = {14};
Curve Loop(15) = {11, 28, -15, -27}; Plane Surface(15) = {15};
Curve Loop(16) = {12, 25, -16, -28}; Plane Surface(16) = {16};

// #################################################################
// #                    Volumes                                    #
// #################################################################
Surface Loop(1) = {1, 2, 5, 6, 7, 8};
Volume(1) = {1};
Surface Loop(2) = {2, 3, 9, 10, 11, 12};
Volume(2) = {2};
Surface Loop(3) = {3, 4, 13, 14, 15, 16};
Volume(3) = {3};
Physical Volume("Layer1", 1) = {2};
Physical Volume("Layer2", 2) = {1};
Physical Volume("Air", 3) = {3};

Field[1] = Box;
Field[1].VIn  = 150.0;
Field[1].VOut = 600.0;
Field[1].XMin = -L; Field[1].XMax = L;
Field[1].YMin = -L; Field[1].YMax = L;
Field[1].ZMin = -1500.0; Field[1].ZMax = 300.0;
Field[1].Thickness = 1500.0;
Background Field = 1;

Mesh.MeshSizeExtendFromBoundary = 0;
Mesh.MeshSizeFromPoints = 0;
Mesh.MeshSizeFromCurvature = 0;
Mesh.MshFileVersion = 2.2;
