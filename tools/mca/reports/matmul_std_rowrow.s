.intel_syntax noprefix
# Matrix::operator* standard path, inner k loop, row-major x row-major
# (the path training takes). Hand-extracted from matrix.s by following the
# taken branches: header -> .LBB15_69 -> .LBB15_71 -> .LBB15_72 -> .LBB15_74.
	cmp	dword ptr [r15 + 8], 0
	je	.LBB15_69
	mov	r9d, dword ptr [r15 + 4]
	imul	r9d, edx
	add	r9d, eax
	movsxd	r10, r9d
	mov	r9, qword ptr [r15 + 16]
	vmovss	xmm1, dword ptr [r9 + 4*r10]
	mov	r10, qword ptr [rcx + 8]
	cmp	dword ptr [r10 + 8], 0
	je	.LBB15_72
	mov	r9d, dword ptr [r10 + 4]
	imul	r9d, eax
	add	r9d, r11d
	movsxd	r9, r9d
	mov	r10, qword ptr [r10 + 16]
	vfmadd231ss	xmm0, xmm1, dword ptr [r10 + 4*r9]
	inc	eax
	cmp	eax, dword ptr [r15 + 4]
	jge	.LBB15_61
