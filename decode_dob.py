from datetime import date

pairs = [(7143424, date(1969,3,13)), (5898240, date(1951,2,26)), (18219008, date(1960,8,22))]

for raw, d in pairs:
    b_be = raw.to_bytes(4, 'big')
    b_le = raw.to_bytes(4, 'little')
    print(f"raw={raw}  hex={hex(raw)}")
    print(f"  date={d}  y={d.year} m={d.month} day={d.day}  doy={d.timetuple().tm_yday}")
    print(f"  bytes BE: {[hex(x) for x in b_be]}")
    print(f"  bytes LE: {[hex(x) for x in b_le]}")

# Check if any pair of bytes encodes year, month, day fields directly
print("\n=== Hypothesis: bytes encode year-1900, month, day, 0 (BE) ===")
for raw, d in pairs:
    b = raw.to_bytes(4, 'big')
    y_try = b[0] + 1900
    m_try = b[1]
    day_try = b[2]
    print(f"  {raw} -> y={y_try} m={m_try} d={day_try}  expected={d}")

print("\n=== Hypothesis: LE bytes encode day, month, year-1900, 0 ===")
for raw, d in pairs:
    b = raw.to_bytes(4, 'little')
    day_try = b[0]
    m_try = b[1]
    y_try = b[2] + 1900
    print(f"  {raw} -> y={y_try} m={m_try} d={day_try}  expected={d}")

print("\n=== Hypothesis: LE bytes encode 0, day, month, year-1900 ===")
for raw, d in pairs:
    b = raw.to_bytes(4, 'little')
    y_try = b[3] + 1900
    m_try = b[2]
    day_try = b[1]
    print(f"  {raw} -> y={y_try} m={m_try} d={day_try}  expected={d}")

print("\n=== BE bytes as BCD ===")
for raw, d in pairs:
    b = raw.to_bytes(4, 'big')
    # BCD decode each nibble pair
    def bcd(byte):
        return (byte >> 4) * 10 + (byte & 0xF)
    vals = [bcd(x) for x in b]
    print(f"  {raw} -> BCD bytes: {vals}  expected={d}")

print("\n=== Hypothesis: 16-bit year + 8-bit month + 8-bit day (LE) ===")
for raw, d in pairs:
    b = raw.to_bytes(4, 'little')
    year = b[0] | (b[1] << 8)
    month = b[2]
    day = b[3]
    print(f"  {raw} -> y={year} m={month} d={day}  expected={d}")

print("\n=== Hypothesis: 8-bit day + 8-bit month + 16-bit year (LE) ===")
for raw, d in pairs:
    b = raw.to_bytes(4, 'little')
    day = b[0]
    month = b[1]
    year = b[2] | (b[3] << 8)
    print(f"  {raw} -> y={year} m={month} d={day}  expected={d}")

print("\n=== Hypothesis: 16-bit year + 8-bit month + 8-bit day (BE) ===")
for raw, d in pairs:
    b = raw.to_bytes(4, 'big')
    year = (b[0] << 8) | b[1]
    month = b[2]
    day = b[3]
    print(f"  {raw} -> y={year} m={month} d={day}  expected={d}")

print("\n=== Hypothesis: raw = year*65536 + month*256 + day ===")
for raw, d in pairs:
    year = raw >> 16
    month = (raw >> 8) & 0xFF
    day = raw & 0xFF
    print(f"  {raw} -> y={year} m={month} d={day}  expected={d}")

print("\n=== Hypothesis: raw = day*65536*256 + month*65536 + (year-base) ===")
for raw, d in pairs:
    # reverse: year in lowest bits?
    year = raw & 0xFFFF
    month = (raw >> 16) & 0xFF
    day = (raw >> 24) & 0xFF
    print(f"  {raw} -> y={year} m={month} d={day}  expected={d}")
