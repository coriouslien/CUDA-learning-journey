<pre>
1. Understand Swizzle<3,4,3>
The general CuTe swizzle notation is:
Swizzle<BBits, MBase, SShift>
Parameter   Value    Meaning
BBits       3        Number of bits involved in the XOR operation
MBase       4        Starting bit position of the destination field
SShift      3        Distance between the source and destination fields

Therefore, for Swizzle<3,4,3>:
- Source field: bits 7, 8, and 9.
- Destination field: bits 4, 5, and 6.
- Bits 0–3 remain unchanged.

Y2  Y1  Y0  Z2  Z1  Z0   M3  M2  M1  M0
|   |   |    |   |   |   |   |   |   | 
V   V   V    |   |   |   |   |   |   |
  Source     V   v   v   |   |   |   |
  3 bits    Destination  V   V   v   V
            3 bits        Unchanged
                           4 bits
                             ^
                             |
                   Swizzle<3 4 3>
                  

Bit positions are numbered from right to left, starting at zero.
The four lowest unchanged bits (bits 0–3) come from the middle parameter 4 in Swizzle<3,4,3>.
1). CuTe Swizzle notation, 2). Visual representation
Swizzle<BBits, MBase, SShift>
Swizzle<  3,     4,      3  >
The fundamental operation is to take the three source bits, shift them to the destination positions, and perform an 
XOR operation.
Since MBase = 4:
- Unchanged lowest bits: 0, 1, 2, 3
- Destination bits: 4, 5, 6
- Source bits: 7, 8, 9
3). What if we change the middle parameter?
Try changing MBase in the interactive example below while keeping BBits = 3 and SShift = 3.
Swizzle<3, 4, 3>
MBase = 2 MBase = 3 MBase = 4

Y2  Y1  Y0  Z2  Z1  Z0   M3  M2  M1  M0
|   |   |    |   |   |   |   |   |   | 
V   V   V    |   |   |   |   |   |   |
  Source     V   v   v   |   |   |   |
  3 bits    Destination  V   V   v   V
            3 bits        Unchanged
                           4 bits
                             ^
                             |
                   Swizzle<3 4 3>

Unchanged lowest bits    0, 1, 2, 3
Destination bits         4, 5, 6
Source bits              7, 8, 9

Swizzle         Unchanged lowest bits  Destination bits  Source bits
Swizzle<3,2,3>  0–1                    2–4               5–7
Swizzle<3,3,3>  0–2                    3–5               6–8
Swizzle<3,4,3>  0–3                    4–6               7–9
Swizzle<3,5,3>  0–4                    5–7               8–10

4). General formula
For a positive SShift:
Swizzle< B,M,S>

Bit field                Starting bit    Ending bit
Unchanged lowest bits    0               M-1
Destination              M               M+B-1
Source                   M+S             M+S+B-1

Substituting B = 3, M = 4, and S = 3:
Unchanged lowest bits = [0,3]
Destination bits = [4,6]
Source bits = [7,9]

One important distinction: MBase = 4 does not mean that only four bits remain unchanged. The source bits (7–9) 
and all higher bits (10 and above) also remain unchanged. Only the destination bits (4–6) can be modified by 
the XOR operation.

  
2. Step 1: Represent x = 128 in binary
We know that:
128=2^7
Therefore, only bit 7 is set to 1.
The value 128 in our previous example was a hypothetical input offset chosen to demonstrate how Swizzle<3,4,3> works.

Although Layout_MN_SW128_Atom<TA> also contains the number 128, these two numbers have different meanings:
- SW128 refers to the 128-byte swizzling mode.
- x = 128 is an original linear offset that we selected as an example to demonstrate the bitwise XOR operation.
1). Where does SW128 come from?
In the Hopper tutorial wgmma_sm90.cu, you have:
auto sA = tile_to_shape(
    GMMA::Layout_MN_SW128_Atom<TA>{},
    make_shape(bM, bK, bP)
);
The layout atom is defined in NVIDIA's include/cute/atom/mma_traits_sm90_gmma.hpp using Swizzle<3,4,3> 
and an underlying layout of shape (1024,8) in bits. 
Notice that:
1024 bits = 128 bytes
The 128 in SW128 indicates the swizzling mode, not a specific input offset.
  
2). Relationship between SW128 and Swizzle<3,4,3>
There is a mathematical relationship:
2^BBits x  2^MBase

Substituting the parameters:
2^3 x 2^4=8 x 16=128 bytes
In other words, the 128-byte swizzling mode operates on eight 16-byte groups.
G0    G1      G2      G3      G4      G5       G6       G7
16B   16B     16B     16B     16B     16B      16B      16B 
0-15  16-31   32-47   48-63   64-79   80-95   96-111    112-127
The lowest four address bits identify a byte within each 16-byte group. The swizzle preserves 
these four bits.
Layout atom            Swizzle          Swizzling width
Layout_MN_SW32_Atom    Swizzle<1,4,3>   32 bytes
Layout_MN_SW64_Atom    Swizzle<2,4,3>   64 bytes
Layout_MN_SW128_Atom   Swizzle<3,4,3>   128 bytes

3). Where does x = 128 come from in our example?
We selected 128 because it is the smallest nonnegative offset that has a nonzero source field for 
Swizzle<3,4,3>.
9    8    7    6    5    4    3    2    1    0
0    0    1    0    0    0    0    0    0    0
|    |    |    |    |    |    |    |    |    |
V    V    V    |    |    |    |    |    |    |
  Source       V    V    V    |    |    |    |
               Destination    V    V    V    V
                              UnChange
 X = 128 = 2^7
We could select any other input offset to demonstrate the swizzle operation.
Original offset x	    Source bits    Swizzled offset x'
0                     000             0
16                    000             16
32                    000             32
64                    000             64
127                   000             127
128                   001             144
144                   001             128
256                   010             288
384                   011             432
Notice that offsets 0–127 remain unchanged because their source bits (7–9) are all zero.
4). An actual example using Layout_MN_SW128_Atom<TA>
Assume that TA is half_t, which occupies two bytes.
The underlying layout atom, before swizzling, is:
Layout<Shape<_64, _8>, Stride<_1, _64>>
In CuTe notation:
(64,8):(1,64)
The original element offset is:
Layout (m,k)=m + 64k
The corresponding byte offset is:
x=(m+64k) x 2
For example, consider the logical coordinate (m=0, k=1):
Layout (0,1)=0+64 x 1=64
Convert the element offset into a byte offset:
x=64 x 2=128 bytes
Now apply the swizzle, assuming a suitably aligned base address:
x'=128 XOR 16=144 bytes
  
Logical coordinate (0,1)
  |
  V
Underlying layout (64,8):(1,64)
Element offset = 64
  |
  V
sizeof(half_t) = 2 bytes
Original byte offset = 128
  |
  V
Swizzle<3,4,3>
Swizzled byte offset = 144
  |
  V
Divide by sizeof(half_t)
Physical element offset = 72

Although I used element offsets for the hypothetical example, the actual
Swizzle<3,4,3> in this GMMA shared-memory layout operates on byte addresses. 

In summary: The 128 in our previous example was selected manually. However, as demonstrated above, an actual byte 
offset of 128 can also be generated by the underlying layout of Layout_MN_SW128_Atom<half_t>.
</pre>
