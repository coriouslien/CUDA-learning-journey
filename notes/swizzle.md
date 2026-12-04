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

Swizzle            Unchanged lowest bits     Destination bits     Source bits
Swizzle<3,2,3>     0–1                       2–4                  5–7
Swizzle<3,3,3>     0–2                       3–5                  6–8
Swizzle<3,4,3>     0–3                       4–6                  7–9
Swizzle<3,5,3>     0–4                       5–7                  8–10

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
The value 128 in our previous example was a hypothetical input offset chosen to demonstrate how Swizzle<3,4,3> 
works.

Although Layout_MN_SW128_Atom<TA> also contains the number 128, these two numbers have different meanings:
- SW128 refers to the 128-byte swizzling mode.
- x = 128 is an original linear offset that we selected as an example to demonstrate the bitwise XOR operation.
1). Where does SW128 come from?
In the Hopper tutorial wgmma_sm90.cu, we have:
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
Original offset x     Source bits     Swizzled offset x'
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
shape : stride
Layout<Shape<_64, _8>, Stride<_1, _64>>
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
  
In summary: The 128 in our previous example was selected manually. However, as demonstrated above, an actual 
byte offset of 128 can also be generated by the underlying layout of Layout_MN_SW128_Atom<half_t>.

x = 128 is just an example. We can choose any valid nonnegative offset to demonstrate Swizzle<3,4,3>.
However, there is a specific reason why we chose 128: 128 is the smallest nonnegative input offset that produces 
a change under Swizzle<3,4,3>.
1. Why 128?
Recall the bit fields of Swizzle<3,4,3>:  
9    8    7    6    5    4    3   2   1    0
Y2   Y1   Y0   Z2   Z1   Z0   M3  M2  M1  M0
512  236  218  64   32   16   8   4   2   1
|    |    |     |   |    |    |    |   |   | 
V    V    V     |   |    |    |    |   |   |
  Source  |     V   v    v    |    |   |   |
  3 bits  |     Destination   V   V    v   V
          |     3 bits        Unchanged
          |                    4 bits
          |
          V
          First source bit: 2^7

The source field starts at bit 7.
The smallest number that sets bit 7 to 1 is:
x=2^7=128
If we select any number between 0 and 127, the source field will contain 000. Consequently, the XOR operation 
will not change the original offset.
2. Compare three different examples
Example: x = 64
   9   8   7   6   5   4   3   2   1   0
x  0   0   0   1   0   0   0   0   0   0     64
x' 0   0   0   1   0   0   0   0   0   0     64
Source = 000 → No change
  
Example: x = 127
   9   8   7   6   5   4   3   2   1   0
x  0   0   0   1   1   1   1   1   1   1     127
x' 0   0   0   1   1   1   1   1   1   1     127
Source = 000 → No change

Example: x = 128
   9   8   7   6   5   4   3   2   1   0
x  0   0   1   0   0   0   0   0   0   0     128
x' 0   0   1   0   0   1   0   0   0   0     144
Source = 001 → Destination bit 4 changes

How did we determine 128 from the swizzle parameters?
Given:
Swizzle<BBits, MBase, SShift>
Swizzle<  3,     4,      3  >
For a positive SShift, the first source bit position is:
MBase+SShift=4+3=7
Therefore, the smallest input offset that produces a change is:
x_min = 2^(MBase+SShift)=2^7=128
For example:
Swizzle         First source bit  Smallest offset that changes
Swizzle<3,2,3>  5                 32
Swizzle<3,3,3>  6                 64
Swizzle<3,4,3>  7                 128
Swizzle<3,5,3>  8                 256  
Chosing x = 128 not because of the name Layout_MN_SW128_Atom<TA>, but because it is the simplest input 
offset that demonstrates a nontrivial XOR transformation for Swizzle<3,4,3>.
Since 128=2^7, we set bit 7 to 1 and all other bits to 0
If we have x = 32=2^5, we set bit 5 to 1 and all other bits to 0
1). Binary representation
Each bit position corresponds to a power of 2. Bit positions start at 0, counting from right to left.
9    8    7    6    5    4    3   2   1    0
512  236  218  64   32   16   8   4   2    1  
0    0    1    0    0    0    0   0   0    0
         2^7 = 218
0    0    0    0    1    0    0   0   0    0
                 2^5 = 32
0    0    1    0    1    0    0   0   0    0
          2^7 + 2^5 = 160

Decimal  Power of 2  Bit set to 1    Binary
1        2^0         0               00000001
2        2^1         1               00000010
4        2^2         2               00000100
8        2^3         3               00001000
16       2^4         4               00010000
32       2^5         5               00100000
64       2^6         6               01000000
128      2^7         7               10000000

2). What happens if we use x = 32 in Swizzle<3,4,3>?
9    8    7    6    5    4     3   2   1    0
512  236  218  64   32   16    8   4   2    1  
0    0    0    0    1    0     0   0   0    0
Source         Destination     Unchanged
000            010             0000
Step 1: Extract source bits 7–9.
y = (32 >> 7) & 7 = 0
We shift right by 7 bits because the source field starts at bit position 7, not because 128=2^7.
Even if we choose a different value for x, we still shift right by 7 bits for Swizzle<3,4,3>.
a). Where does the shift value 7 come from?
Recall the CuTe swizzle notation:
Swizzle<BBits, MBase, SShift>
Swizzle<  3,     4,      3  >
The starting position of the source field is:
MBase + SShift = 4+3=7
9   8   7   6   5   4    3   2   1   0
Y2  Y1  Y0  Z2  Z1  Z0   M3  M2  M1  M0
|   |   |    |   |   |   |   |   |   | 
V   V   V    |   |   |   |   |   |   |
  Source     V   v   v   |   |   |   |
  3 bits    Destination  V   V   v   V
            3 bits        Unchanged
                           4 bits
      Y0      
      |
      |
      Starting bit: 4 + 3 = 7  
We want to extract source bits 7, 8, and 9. To accomplish this, we first move those three bits to positions 
0, 1, and 2.
Therefore, we shift x right by 7 bits.

b). What exactly does x >> 7 do?
Suppose x = 128.
128=2^7
9    8    7    6    5    4     3   2   1    0
512  236  218  64   32   16    8   4   2    1  
0    0    1    0    0    0     0   0   0    0  
|    |    |
|    |    |
|    |     ----------------------------------  Right shift 7 bits
|    ----------------------------------     |
|                                      |    |
-----------------------------------    |    |
                                   |   |    |
0    0    0    0    0    0     0   0   0    1  After x >> 7 = 1

The following bit movements occur:
Original bit position   Operation   New bit position
9                       9 − 7       2
8                       8 − 7       1
7                       7 − 7       0
Now the three source bits are located at the three lowest bit positions.
c). What if we choose x = 256 instead?
256=2^8
We set bit 8 to 1.
Do we shift right by 8 bits? No. We still shift right by 7 bits because the starting position of the source 
field has not changed.
Bit position:  9 8 7 | 6 5 4 | 3 2 1 0

x = 256        0 1 0 | 0 0 0 | 0 0 0 0

x >> 7         0 0 0 | 0 0 0 | 0 0 1 0   256 >> 7=2
Therefore:
256 >> 7=2
d). Why are there two 7s in the expression?
y = (x >> 7) & 7;
Although both numbers are 7, they have completely different meanings.
Expression	Calculation	Purpose
x >> 7	MBase + SShift = 4 + 3	Move the source field to the lowest bit positions
& 7	2^BBits - 1 = 2³ - 1	Preserve exactly three bits using the mask 0b111
We can rewrite the expression using the swizzle parameters:
constexpr int BBits  = 3;
constexpr int MBase  = 4;
constexpr int SShift = 3;

constexpr int source_start = MBase + SShift;  // 7
constexpr int mask = (1 << BBits) - 1;         // 7
unsigned int y = (x >> source_start) & mask;
The right-shift amount is determined by the swizzle parameters, not by the value of x.
Right-shift amount = MBase + SShift=7
This formula applies to the positive SShift case we are currently studying.  
We use bitmask 7 because BBits = 3 in Swizzle<3,4,3>, and we want to extract exactly three bits from the 
source field.
a). Why is the bitmask 7?
The decimal number 7 has the following binary representation:
7=2^2+2^1+2^0=4+2+1
Bit position:  7 6 5 4 3 2 1 0
Decimal 7:     0 0 0 0 0 1 1 1
Notice that the lowest three bits are all 1.
When we perform a bitwise AND (&) operation with 7, we preserve the lowest three bits and clear all other 
bits.
b. How do we calculate the bitmask?
Recall the swizzle parameters:
Swizzle<BBits, MBase, SShift>
Swizzle<  3,     4,      3  >
The general formula for the bitmask is:
Bitmask = 2^BBits-1
Since BBits = 3:
Bitmask=2^3-1=8-1=7
In C++, we can write:
constexpr int BBits = 3;
constexpr int mask = (1 << BBits) - 1;
Step by step:
1          = 00000001
1 << 3     = 00001000  (8)
(1<<3) - 1 = 00000111  (7)

c). What does the bitmask actually do?
Recall the bitwise AND truth table:
A   B   A & B
0   0   0
0   1   0
1   0   0
1   1   1
There are two important rules:
- x & 1 preserves the original bit.
- x & 0 clears the original bit.
Suppose that after shifting right by seven bits, we obtain the following hypothetical binary value:
7    6    5    4    3   2   1    0
0    0    0    1    1   1   0    1  x >> 7
0    0    0    0    0   1   1    1  & 7
0    0    0    0    0   1   0    1  Result
                        Preserved bits
Only bits 0, 1, and 2 are preserved. All higher bits are cleared.
The result is 00000101, which is decimal 5.
Without the bitmask, we might retain unwanted higher bits that do not belong to the source field.
d). What if BBits is different?
BBits   Formula   Decimal mask   Binary mask
1       2^1-1     1              00000001
2       2^2-1     3              00000011
3       2^3-1     7              00000111
4       2^4-1    15              00001111
5       2^5-1    31              00011111
6       2^6-1    63              00111111

e). Return to our original expression
y = (x >> 7) & 7;
For Swizzle<3,4,3>, the two numbers 7 come from different parameters.
Operation	Determined by	Purpose
>> 7	MBase + SShift	Move the source bits to positions 0–2
& 7	2^(BBits)-1	Preserve only those three bits
We use bitmask 7 not because we shift by seven bits, but because we want to preserve three bits. 
The fact that both numbers happen to be 7 is a coincidence.

Since we have BBit = 3,  2^3-1 = 7. Bitmask = 7
If we have BBit = 4 (this is just an example), 2^4-1 = 15. Bitmask = 15.
  
Step 2: Shift the extracted value to the destination field.
y << 4 = 0
Step 3: XOR with the original offset.
x'=32 XOR 0=32
Therefore:
x'=32
The original offset remains unchanged because all three source bits are zero.
This is precisely why we chose 128 instead of 32 in our original example. The value 128 sets a bit in the 
source field, whereas 32 sets a bit in the destination field.

3. Step 2: Extract the source field
The expression from the previous post is:
y = (x >> 7) & 7;

There are two separate operations here.
3.1 Shift x right by 7 bits
x      = 0b0010000000;  // 128
x >> 7 = 0b0000000001;  // 1
The bit originally located at position 7 is now located at position 0.
128 >> 7=1

3.2 Apply the bitmask & 7
Why do we use 7?
Because we want to extract exactly three bits.
2^3-1=7

The binary representation of 7 is 111.
  0000000001    x >> 7
& 0000000111    mask
------------
  0000000001    result = 1

The bitmask preserves bits 0–2 and clears all other bits.

Therefore:
y = (128 >> 7) & 7;
// y = 1

At this point, we have successfully extracted the three source bits from the original offset.
4. Step 3: Move the extracted bits to the destination field
The destination field starts at bit 4. Therefore, we shift y left by four bits.
y      = 0b0000000001;  // 1
y << 4 = 0b0000010000;  // 16
  
9    8    7    6    5    4     3   2   1    0
512  236  218  64   32   16    8   4   2    1  
0    0    0    0    0    0     0   0   0    1
0    0    0    0    0    1     0   0   0    0  left shift by 4  
                         bit 4 = 16

The bit originally extracted from position 7 is now positioned at bit 4.
1 << 4=1 x 2^4=16

5. Step 4: XOR with the original offset
Now we perform an XOR operation between the original offset and the shifted value.

Remember the XOR truth table:
A  B   A XOR B
0  0   0
0  1   1
1  0   1
1  1   0

Our operation is:
x'=128 XOR 16
9    8    7    6    5    4     3   2   1    0
512  236  218  64   32   16    8   4   2    1  
0    0    1    0    0    0     0   0   0    0       128
0    0    0    0    0    1     0   0   0    0        16
0    0    1    0    0    1     0   0   0    0  XOR  144  

The resulting binary representation has both bit 7 and bit 4 set to 1.
x'=2^7+2^4
x'=128+16=144

Notice that the original source bit at position 7 is not removed. We only modify the destination field 
through the XOR operation.
  
6. Complete C++ example
The following is a simplified implementation of the same swizzle operation.
#include <iostream>
#include <bitset>

int main()
{
    unsigned int x = 128;

    // Extract source bits 7-9
    unsigned int y = (x >> 7) & 0b111;

    // Move source bits to destination bits 4-6
    unsigned int z = y << 4;

    // XOR with the original offset
    unsigned int result = x ^ z;

    std::cout << "x      = "
              << std::bitset<10>(x) << '\n';

    std::cout << "y      = "
              << std::bitset<10>(y) << '\n';

    std::cout << "z      = "
              << std::bitset<10>(z) << '\n';

    std::cout << "result = "
              << std::bitset<10>(result) << '\n';

    std::cout << "Swizzled offset = "
              << result << '\n';

    return 0;
}


Expected output:
x      = 0010000000
y      = 0000000001
z      = 0000010000
result = 0010010000
Swizzled offset = 144

8. A simpler way to implement the same swizzle
Instead of extracting the source bits and then shifting them left, we can directly mask the source bits and shift 
them right by three positions.
unsigned int source_mask = 0b111 << 7;
unsigned int result = x ^ ((x & source_mask) >> 3);

This is closer to how CuTe implements the swizzle operation.
Both implementations are equivalent:
// Method 1
result = x ^ (((x >> 7) & 7) << 4);

// Method 2
result = x ^ ((x & (7 << 7)) >> 3);


9. Why is this important in CuTe?
In the context of the Hopper GEMM tutorial, swizzling changes the physical shared-memory layout without 
changing the logical coordinates of the matrix elements. An appropriately selected swizzle can help reduce 
shared-memory bank conflicts.

For this hypothetical example:
Property	Value
Original linear offset	128
Swizzled linear offset	144
Source field before swizzling	001
Source field after swizzling	001
Destination field before swizzling	000
Destination field after swizzling	001

We are treating x as an element offset for illustration. In an actual CuTe layout, the offset units depend on 
the layout and how it is constructed.

The most important concept to remember is that Swizzle<3,4,3> XORs bits 7–9 into bits 4–6 while preserving all 
the other bits of the original offset.

</pre>
