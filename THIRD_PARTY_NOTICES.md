# Third-party notices

The integration points and SYCL backend interfaces in Pepperpot refer to
[llama.cpp b13673](https://github.com/ggml-org/llama.cpp/tree/b13673).
The [upstream SYCL executor](https://github.com/ggml-org/llama.cpp/blob/b13673/ggml/src/ggml-sycl/ggml-sycl.cpp)
also carries these notices, which the patch leaves in place:

> MIT license<br>
> Copyright (C) 2024 Intel Corporation<br>
> SPDX-License-Identifier: MIT
>
> Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.<br>
> See https://llvm.org/LICENSE.txt for license information.<br>
> SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

The following is llama.cpp's top-level license. These notices apply to
upstream material. The original Pepperpot additions have their own
[MIT license](LICENSE). LiquidAI's model weights are not distributed here
and remain subject to their own terms.

MIT License

Copyright (c) 2023-2026 The ggml authors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
