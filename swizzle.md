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
1). CuTe Swizzle notation, 2. Visual representation
Swizzle<BBits, MBase, SShift>
Swizzle<  3,     4,      3  >
The fundamental operation is to take the three source bits, shift them to the destination positions, and perform an 
XOR operation.
Since MBase = 4:
- Unchanged lowest bits: 0, 1, 2, 3
- Destination bits: 4, 5, 6
- Source bits: 7, 8, 9
3. What if we change the middle parameter?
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

                     
2. Step 1: Represent x = 128 in binary
We know that:
128=2^7
Therefore, only bit 7 is set to 1.

</pre>
