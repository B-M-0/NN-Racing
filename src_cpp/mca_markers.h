#ifndef MCA_MARKERS_H
#define MCA_MARKERS_H

#if defined(NN_MCA)
#define MCA_BEGIN(name) __asm__ volatile("# LLVM-MCA-BEGIN " name)
#define MCA_END(name) __asm__ volatile("# LLVM-MCA-END " name)
#else
#define MCA_BEGIN(name)
#define MCA_END(name)
#endif

#endif // MCA_MARKERS_H