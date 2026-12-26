uint i = thread_position_in_grid.x;
long ai = (long)i * a_strides[0], bi = (long)i * b_strides[0], di = (long)i * d_strides[0];
long ak = a_strides[1], bk = b_strides[1], dk = d_strides[1];
float3 x = float3(a[ai], a[ai+ak], a[ai+2*ak]);
float3 y = float3(b[bi], b[bi+bk], b[bi+2*bk]);
float3 n = float3(d[di], d[di+dk], d[di+2*dk]);
out[i] = 2.0f * metal::min(metal::abs(metal::dot(x,n)), metal::abs(metal::dot(y,n)));
