file(READ "${INPUT_FILE}" CONTENT HEX)
string(LENGTH "${CONTENT}" HEX_LEN)
math(EXPR BYTE_LEN "${HEX_LEN} / 2")

# Split hex string into 0xNN, bytes (16 bytes per line)
string(REGEX REPLACE "([0-9a-f][0-9a-f])" "0x\\1," BYTES "${CONTENT}")
string(REGEX REPLACE "((0x[0-9a-f][0-9a-f],){16})" "\\1\n    " BYTES_FORMATTED "${BYTES}")

set(OUT_TEXT "#pragma once\n#include <cstddef>\n\nnamespace fibo2 {\nstatic const unsigned char kEmbeddedUiHtmlBytes[] = {\n    ${BYTES_FORMATTED}0x00\n};\nstatic const char* kEmbeddedUiHtml = reinterpret_cast<const char*>(kEmbeddedUiHtmlBytes);\nstatic constexpr size_t kEmbeddedUiHtmlLen = ${BYTE_LEN};\n} // namespace fibo2\n")
file(WRITE "${OUTPUT_FILE}" "${OUT_TEXT}")
